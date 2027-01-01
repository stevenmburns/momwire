"""momwire as a resident SimNEC engine — the ``nec2c`` portal daemon.

SimNEC (``nec2/NEC2Daemon``) starts one NEC-2 process and keeps it: decks
arrive on stdin framed by an ``NX`` card, printouts leave on stdout, and the
Java side blocks in ``readLine()`` until it sees the ``NX`` data-card echo.
This module is that process, with momwire behind it instead of nec2c.
Standalone use (a shell redirect instead of SimNEC) gets one extension the
Java side never exercises: ``EN`` — a stock deck's final card — also
terminates a frame, and ends the run the way genuine nec2c does (#901).

The contract is pinned in ``docs/2026-08-08-simnec-execute-grammar.md``
(issue #792 units 1-3) and in the 36 oracle deck/printout pairs under
``tests/fixtures/nec_portal/``. Everything here — column widths, header
strings, section order, the stderr discipline — is copied out
of those two sources. **Layout is the contract; the numbers are momwire's.**
A different basis and kernel will never reproduce nec2c digit for digit, and
SimNEC does not need it to: it reads exactly two numbers per
``ANTENNA INPUT PARAMETERS`` row (the CURRENT real/imaginary columns, fields 4
and 5 of an 11-token row) and builds its Y matrix from them.

The dialect is momwire's
------------------------
Since #846 phase II this module owns the PROTOCOL and momwire owns the
LANGUAGE. ``momwire.deck.parse(text, dialect="nec2")`` reads the deck against
the normative grammar published at
momwire.dev/reference/deck-grammar-nec2 — every card, every field, every
refusal message — and ``momwire.deck.build_solver`` maps the resulting
dialect-neutral ``DeckModel`` onto a solver family plus the ``PortPlan`` that
says what its ports mean. What is left here is what a solver has no vocabulary
for: NEC's tags and global segment numbers, the column-exact printout, the
resident stdin framing, and the port algebra that stamps a load onto a
solution the fill knows nothing about.

The dialect describes a structure of thin wires, driven by voltage sources,
optionally over a ground, **plus the two-port circuits NEC attaches to it**:
``TL`` and ``NT``. What it excludes is what is not a wire — surface patches,
arcs, helices, the numerical Green's function.

The network cards were once refused by name here, as out of an "antenna-only"
grammar (#930). momwire#456 phase C reversed that: NEC-2 solves them natively,
so serving them makes this dialect *more* byte-faithful to the engine it
emulates, and two of the three drop-in seams emit them (``NT`` in 53 of the
457 bundled 4nec2 models, ``TL`` in 45; EZNEC's feed-system examples are
network models outright). SimNEC's own ``NECSource`` is the exception that
does not care — it never writes them and its state machine never reads the
sections they print — which is why the three network decks in the reference
corpus are hand-authored probes.

Scope (units 2 and 3 — the whole portal dialect bar the long tail):

* the version probe, the resident stdin loop, the ``NX`` sentinel;
* ``CM``/``CE`` directives ``QQ`` (quiet) and ``FF`` (the one stderr line);
* geometry ``GW``/``GM``/``GS``/``GE``, environment ``GN 0/1/2`` and ``GD``,
  loading ``LD 0/1/4/5``, insulation ``IS``, excitation ``EX 0``, ``FR``,
  ``EK`` (the extended thin-wire kernel, honoured since #849 — every I1
  except -1 enables it, matching nec2c), and ``XQ``; (Ward's ``YY``
  report card was retired in #839 — abandoned upstream, its only sender
  a dev benchmark);
* unit 3: ``RP 0/2/3`` radiation patterns and ``NE``/``NH`` near-field grids
  — each of which is also an *execute* card in its own right (they run the
  pending group, so a bare ``XQ`` after one of them re-runs nothing);
* issue #800: ``MP``, the ae6ty multicore hint SimNEC emits automatically past
  256 segments — parsed, echoed, and its one advisory line reproduced, with the
  ``#Proc``/``blockSize`` numbers deliberately not acted on (see
  :class:`Multiprocessing`) — and ``PT``, which turned out to be a plain
  toggle on the ``CURRENTS AND LOCATION`` table rather than anything entangled
  with the plane-wave excitation SimNEC wraps it in (see
  :class:`PrintControl`);
* issue #800 (tail): ``GD``, NEC-2's additional-ground-parameters card, which
  SimNEC's EZNEC-derived examples carry and forward — parsed, echoed, and
  otherwise inert. **Fidelity note:** ``GD``'s second medium reaches NEC only
  through the far field, and only through the ``RP`` card's cliff and
  ground-screen modes (``RP 1``-``RP 6``); it never enters the matrix, so
  every impedance and current is unchanged by it, and the ``RP 0`` pattern
  this engine computes is byte-identical with and without the card (measured
  both ways on the oracle). The modes where it WOULD move the pattern are
  already refused by name at the ``RP`` card, so nothing here answers a
  second-medium question by pretending the medium is not there
  (see :class:`SecondMedium`);
* the printout sections SimNEC's state machine walks: banner, comments, data
  cards, structure specification, segmentation data, frequency, structure
  impedance loading, antenna environment, matrix timing, antenna input
  parameters, currents and location, power budget, radiation patterns,
  near electric/magnetic fields.

Refused, with the grammar's own message: ``GA``/``GH``/``GC``/``GF``
(geometry out of dialect), ``SY``, ``SP``/``SM`` (surface patches), ``RP``
modes 1 and 4-6, spherical ``NE``/``NH`` grids, ``GN`` radial-wire ground
screens, ``EX`` types other than 0, ``LD`` types 2/3/6/7 and the ranges that
cannot expand, the four ``IS`` cases a lossless whole-wire jacket cannot
express, and the three network cases NEC itself halts on or destroys in
silence (a nonpositive endpoint segment, a zero ``TL`` impedance, the
non-contiguous destroy pattern). Every one of them takes the error path below
rather than crashing the daemon — the printout says which card and why, and
the ``NX`` sentinel is still emitted.

**How a network is answered.** ``momwire.deck`` reads ``TL``/``NT``, resolves
where they attach and translates their six reals into circuit branches
(``deck/_networks.py``); every endpoint becomes a port, sharing the gap when a
feed or a load already cut one there; and ``DeckSolver.solve_group`` hands the
loaded structure's port admittance to ``momwire.networks``' ``NetworkReducer``
as one matrix. Two blocks then join the printout ahead of ``ANTENNA INPUT
PARAMETERS`` — ``NETWORK DATA`` and ``STRUCTURE EXCITATION DATA AT NETWORK
CONNECTION POINTS`` — and ``NETWORK LOSS`` in the power budget stops being
identically zero.

The composition is guarded so that a deck with no network cards takes the
arithmetic it always took, unchanged to the bit: 44 of the 51 reference
fixtures print the same bytes before and after the network solve landed, which
is the gate that says this widened the dialect rather than perturbed it.

Where the physics citations point
---------------------------------
Comments below that name a NEC routine — ``FFLD``, ``RDPAT``, ``DB10``, the
main program's card reader — cite the ORIGINAL NEC-2 FORTRAN, a US government
work in the public domain: ``nec2dx.f`` (NEC-2D, Lawrence Livermore National
Laboratory, "FILE CREATED 4/11/80", double-precision revision 6/4/85),
cross-checked against the single-precision ``nec2-1.2.1.2.f`` of the same
lineage, and the equations of the public Program Description (Burke & Poggio,
*NEC-2 Part I: Theory*, cited by equation number). No C translation is cited
anywhere in this file; ``tests/fixtures/nec_portal/README.md`` carries the
provenance record in full.

The architectural win over the oracle
-------------------------------------
SimNEC probes an N-port antenna by writing N ``XQ`` groups, one ``EX`` per
port per group (``nec2/NECSource.sensorLines``), and the oracle re-runs the
whole MoM solve — fill, factor, solve — once per group. It pays N fills for
one matrix.

We do not. A deck's execute groups all share one geometry, so this module
takes the UNION of every group's ``EX`` segment (plus every ``LD`` segment) as
the momwire port set, fills and factors ONCE per (geometry, frequency), and
gets the per-port basis-coefficient columns X out of the same LU
back-substitution that produces the short-circuit Y matrix. Every execute
group after that is linear algebra on cached factors: the group's port
voltages give ``coeffs = X @ V`` and its currents ``I = Y @ V``. N sources
cost one fill, not N.

And the deck need not be the boundary either. The protocol is stateless — a
sweep arrives as N independent decks, each re-sending the whole geometry — but
the ENGINE may remember, so with ``--cache`` a solver is kept ACROSS decks
under a key that is the operator's own identity (``_operator_key``,
``_solver_for``). A knob returned to a value already probed, a restarted
sweep, a crew member handed the same structure at a different frequency:
geometry parse, mesh, port maps and every fill already paid are reused,
bounded by an LRU cap on estimated resident bytes. The printout is identical
either way — that is the whole correctness claim, and it is what the tests
assert.

That is OFF by default. The saving is real and measured on the bench, but the
workload it exploits is a live SimNEC session's re-probe rate, which nobody
has measured — so the shipped default stays the behaviour that has been
validated, and ``--cache-stats PATH`` answers the question first: it counts
what a cache WOULD have served while solving every deck fresh, and writes the
tally to a file after every deck. Nothing about either flag reaches stdout or
stderr; the protocol is byte-identical in all three modes.
"""

from __future__ import annotations

import contextlib
import functools
import io
import itertools
import json
import math
import os
import sys
import time
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Callable

import momwire_serve_client as _mech
import numpy as np

from ... import _features, _nec2_end_cap, _point_gap
from ..._constants import C_LIGHT as _C_LIGHT
from ...deck import (
    BASES,
    Card,
    DeckError,
    Environment,
    build_solver,
    parse_card,
    prepare_mesh,
)
from ...deck import parse_with_structure

# The card semantics of ``TL``/``NT`` — the six reals as circuit branches, and
# the flat ``Network`` its reducer takes. It lives in ``momwire.deck`` because
# semantics live ONCE and the dialect is where a card's meaning is decided
# (design doc ``networks-move-into-the-engine.md``); the portal supplies the
# only thing that module cannot know, which is the antenna's admittance.
from ...deck._networks import (
    build_reducer,
    card_branches,
    live_cards,
    nec_line_wavelength,
    reduced_ports,
)

# Which solver families take a deck's ``LD`` lumped load as their OWN
# construction kwarg instead of as the port-algebra stamp every other family
# shares (momwire#432 — razor, which this front door no longer serves,
# momwire#821; the tuple is the seam's).  ``build_solver`` reads it to decide how
# to spell a load's translation; the power budget has to read the same tuple,
# because "the fill already carries Z_L" and "the port algebra must stamp Z_L"
# are the same fact asked from two directions, and a budget that guessed
# separately would be exactly the disagreement momwire#433 found.
from ..._identity_memo import frozen_tuple
from ..._basis_names import canonical_basis, deprecation_note, retired_refusal
from ...deck._solver import (
    _NATIVE_LOADING,
    NEC2_BASES,
    basis_from_program_name,
    nec2_layout_from_program_name,
)

# The NEC-level view of a deck's geometry: the flat wire list after every
# GM/GS transform and both connection passes, carrying the TAGS and the
# (tag, segment) resolver. ``momwire.deck``'s public surface deliberately
# stops at the dialect-neutral ``DeckModel``, whose vocabulary has no tags,
# no segment numbers and no card ordinals (spec ``#the-deckmodel``) — but
# every table in this printout is addressed in exactly those terms, so the
# portal needs the layer underneath the model as well. Since #846 phase III
# that is an ordinary intra-package import between two subpackages of one
# distribution rather than a reach across a package boundary; momwire#370
# asks whether ``Nec2Structure`` should be promoted to ``momwire.deck``'s
# public surface anyway, which only becomes load-bearing if the portal is
# ever a third-party consumer again.
from ...deck._nec2 import (
    _LD_RUN_TRANSPARENT,
    REFUSE_NEAR_FIELD_REFL_COEF,
    ex0_volts,
)

# `LD 0`'s series R + jwL + 1/(jwC): the network core's own evaluator, the
# one the design library and `momwire.networks` already read. The portal kept
# a copy "COPIED, not imported" from antennaknobs (#846: the portal depends on
# momwire alone) — but the evaluator is momwire's, and an `LD` card gives R, L
# and C and nothing else, so it is called with no finite-Q terms and its
# arithmetic is the copy's to the bit (momwire#1336).
from ...networks._reduce import _series_rlc_impedance
from ...deck._nec2_geometry import _SMIN

from ...serve import Seam, run_session

# The far-zone readout used to live in this module. momwire#719 U1 moved it
# to ``momwire._far_readout`` — a neutral home neither dialect front end
# owns — which closed the only eznec -> portal import (the ranked extraction
# backlog, momwire#429, is what marked that import as debt). Imported back
# here for this module's own internal use, under the ``as name`` idiom so the
# names stay module attributes: `from momwire.dropin.nec2c._portal import
# _far_moments`-style call sites already in the corpus (tests, scripts) keep
# working unchanged.
from ..._far_readout import (
    EPS0 as EPS0,
    ETA0 as ETA0,
    Ground as Ground,
    _FIELD_FLOOR2 as _FIELD_FLOOR2,
    _cliff_image_moments as _cliff_image_moments,
    _cliff_medium_2 as _cliff_medium_2,
    _element_fields as _element_fields,
    _far_moments as _far_moments,
    _gain_db as _gain_db,
    _image_moments as _image_moments,
    _libm as _libm,
    _phase_deg as _phase_deg,
    _phase_deg_grid as _phase_deg_grid,
    _polarisation as _polarisation,
    average_gain,
    pattern_fields,
)
from ... import _lapack, _mesh_walk
from ..._load_power import lumped_load_power
from ..._near_buried import element_counts
from ..._near_readout import (
    NEAR_FIELD_SUBDIV,
    near_field_at,
    near_ground,
    near_point_refusal,
    rectangular_grid,
)
from ..._vec3 import norm3, dot3
from .._advisories import _advisories_routed, deck_scoped

# --basis choices (mirrors the CLI's MOMWIRE_BASES/VARIANTS subset that makes
# sense behind SimNEC): name -> (solver class, solver kwargs, banner suffix).
# Two portal-dialog entries differing only in --basis give a SimNEC user
# cross-basis validation inside SimNEC itself; `-converged` is the
# recommended setting for near-open high-Q feeds (momwire#213), the class
# where the live session measured the largest cross-engine gap.
# `sinusoidal` is the NEC-closest rung of that ladder — three-term basis,
# collocation testing, Eq-187 delta gap — so it answers "does momwire
# reproduce NEC-2's behaviour, mesh walk and all" rather than "what does a
# better-converged basis say". It has no `-converged` twin on purpose: the
# zero-width point gap has no collocation RHS (momwire#212) and the solver
# refuses it rather than silently serving the segment gap, which is the same
# constraint the CLI's MOMWIRE_BASIS_VARIANTS records.
# `bs1` (issue #821) is the degree axis instead: same BSplineSolver
# class as `bs2`, degree=1 bound — a d1-vs-d2 convergence check a SimNEC
# user can run as two portal entries, zero new physics. `bs3` (momwire#1782)
# is that axis's degree 3.
# `hmatrix` and `arrayblock` (issue #830, on Ward's ask for large arrays) are
# a third axis again: the SAME B-spline physics as `bs2`, solved by an
# accelerated operator instead of a dense fill — hierarchical ACA compression
# for `hmatrix`, and for `arrayblock` the element-aware block decomposition
# that becomes an FFT convolution over a regular same-shape lattice. Neither
# is a fidelity choice, so neither has a `-converged` twin and neither can be
# read against `bs2` as a physics A/B: they answer "can this deck be
# solved at array scale", and their answers must AGREE with `bs2` to the
# iterative solve tolerance. `arrayblock` degrades to the parent H-matrix on
# a deck with no repeated-block structure (momwire#143 `_degenerate_partition`)
# rather than refusing, so both entries are safe on arbitrary decks.
# No razor name here (momwire#821). `razor-2p` / `razor-nec5` were portal
# entries from momwire#432 (banner suffixes `+razor2p` / `+razor5`) until the
# `centre_feeds` gate momwire#673 declared landed at the `nec2` seam: this
# dialect addresses segment CENTRES, razor places its gap at the nearest
# KNOT, and every parsed deck carries an `EX`, so `deck.build_solver` refuses
# razor for every deck this front door can be handed. The roster the portal
# reads is therefore `deck.NEC2_BASES`, the subset of `deck.BASES` whose
# `capabilities.centre_feeds` is True; a razor name still resolves off a
# copy's filename or `--basis` and is refused at configure time with the
# family's declared reason (:func:`configure_engine`), so a host's `-version`
# probe fails fast rather than every deck erroring. What razor's tenure here
# left behind is shared code every basis rides: `deck._solver.in_solver_ports`
# renumbers the plan onto the rows `build_solver` actually built (#588), and
# the budget reads `_NATIVE_LOADING` (#433) — both are the seam's, and the
# NEC-5 dialect that still serves razor uses them.
_BANNER_SUFFIXES = {
    "bs2": "",
    "bs1": "+bs1",
    "bs3": "+bs3",
    "hmatrix": "+hm",
    "arrayblock": "+ab",
    "sinusoidal": "+sin",
    "sg": "+sg",
    "pulse": "+pulse",
}
# ONE roster, read one way (#846 phase III). The portal and the dialect used
# to keep parallel tables spelt to match (momwire#359); as siblings in one
# package the portal simply reads ``momwire.deck.NEC2_BASES`` — the names
# that serve THIS dialect (momwire#821) — and adds the only column that is
# its own business, the banner suffix. The solve itself goes through
# ``build_solver(model, basis=name)``, so the class and kwargs here are used
# for nothing but the operator cache key; deriving them from the same mapping
# the solve uses is what makes the key honest. A basis added to
# ``deck.NEC2_BASES`` without a suffix decision raises KeyError at import —
# the one-way link stated as a failure, not a comment.
_BASES = {
    name: (cls, kwargs, _BANNER_SUFFIXES[name])
    for name, (cls, kwargs) in NEC2_BASES.items()
}
_active_basis = _BASES["bs2"]
# The same name, as ``momwire.deck.build_solver`` takes it.
_active_basis_name = "bs2"
# The deprecated spelling that selected it (momwire#2091), or None: the
# banner's VERSION line notes it (`_banner_lines`).
_active_basis_spelled: str | None = None
# The printout layout this invocation writes (momwire#2138): ``"nec2c"``,
# the SimNEC/nec2c one every printer in this module spells, or ``"nec2d"``,
# LLNL's Fortran NEC-2 layout (:mod:`._nec2d`) for 4nec2.  Read off the
# program name by :func:`configure_engine`; the deck reading and the solve
# are the same under both.
_active_layout = "nec2c"

__all__ = [
    "BANNER_VERSION",
    "PROBE_VERSION",
    "REMOVED_FLAG_REFUSAL",
    "nec2_launcher_name",
    "probe_version",
    "deck_frame",
    "engine_scope",
    "main",
    "render_deck",
    "run_deck",
]

# --------------------------------------------------------------------------
# identity
# --------------------------------------------------------------------------

# ``Execute.testCommand()`` matches the FIRST LINE of `<cmd> -version`, trimmed,
# against four anchored regexes. We answer the FOURTH, ``versionNECd =
# (NEC\d+\D.*)`` — honest identity, sanctioned by Ward (2026-08-08: "If you
# respond with something like NEC2text#.# things will work") and verified
# against the 5.1a0 bytecode (issue #828; grammar doc, 2026-08-09 addendum):
# a versionNECd match calls ``setVersion(line)`` and returns success — group(1)
# is never read, nothing is Double-parsed, there is no version floor, and NO
# engine state is set. The engine enum (and with it the daemon class, the
# sensor-row offsets, and every dialect switch) comes from the EXECUTABLE
# FILENAME alone, so the binary must keep ``nec2c`` in its name (and its path
# must not contain the substring ``out``). The string SimNEC stores is shown
# in the portal dialog's NECVersion row, echoed back to us as a ``CM version``
# card on every deck, and re-read once by ``Options.getEngine()``, whose
# ``[a-zA-Z]*([0-9])+?(.*)`` must extract "2" (the W7EL insulation gate tests
# it) — which is why the identity must start with ``NEC2`` (exact case, and a
# non-digit right after the 2) and why the tail after it is genuinely free.
# The #.# tail is genuinely free on the NECd path, so it carries the real
# package version — **momwire's own**, since #846 phase III moved the portal
# inside the engine (design doc §5). The engine's version is the number that
# changes solve results, so this is the semantically correct thing for the
# probe to report: under any wrapper-package scheme the probe reports a number
# that can sit still while the engine under it moves. The optics cost was taken
# deliberately and once: the tail went DOWN at the move (antennaknobs 0.52 →
# momwire 0.30), and it restarts lower to track the thing that matters.
# The number comes from `momwire_serve_client.dist_version`, the one owner the
# thin clients and the EZNEC stamp read too: a frozen bundle's BAKED version
# first, so a release extracted over an older one cannot probe as the older one
# (momwire#1277), and the installed metadata otherwise.  Installed-metadata
# caveat: an editable install reports the version recorded at `pip install -e`
# time, so a dev box that skipped the reinstall after a bump probes the stale
# number — cosmetic there, and always correct on a wheel install.
#
# momwire#1606 replaced the ``NEC2momwire.<major>.<minor>`` line with the
# four-field one every launcher answers (``momwire_serve_client
# .version_line``): ``NEC2 momwire-nec2c [sb] <version>``. It still starts
# ``NEC2`` with a non-digit after the 2, for every reason above.


def nec2_launcher_name(suffix: str | None, layout: str = "nec2c") -> str:
    """The launcher's name from what its file name selects: ``momwire-nec2c``
    for none, ``momwire-nec2c-<suffix>`` for a copy named for a basis, and
    the same under ``nec2d`` for the NEC-2D launchers (momwire#2138).  Only
    the NAME counts: ``--basis`` and ``MOMWIRE_NEC2C_BASIS`` pick the engine
    but never change the ``-version`` line, which is the launcher's."""
    return f"momwire-{layout}-{suffix}" if suffix else f"momwire-{layout}"


def probe_version(suffix: str | None = None, layout: str = "nec2c") -> str:
    """The ``-version`` line (momwire#1606) for a launcher whose file name
    selects ``suffix`` (``_filename_basis``).  A NEC-2D launcher answers
    ``NEC2 momwire-nec2d ...``: the same deck dialect, its own name."""
    return _mech.version_line("NEC2", nec2_launcher_name(suffix, layout))


PROBE_VERSION = probe_version()

# The one flag this engine used to take and no longer does (momwire#1658): it
# chose the pre-#828 masquerade answer to `-version`. A portal-dialog command
# line saved with it is refused at the probe, by name, rather than having the
# flag dropped silently or read as something else.
REMOVED_FLAG_REFUSAL = (
    "--legacy-probe was removed in momwire 0.83.0; "
    "drop it from the portal dialog command line"
)

# The banner inside a printout is NOT version-checked: the four regexes are
# ``lookingAt()``, i.e. anchored, and the banner line is prefixed ``VERSION:``
# so none of them can match it.  That makes it the safe place to say who we
# actually are.
BANNER_VERSION = "nec2c.ae6ty.momwire.9.1"

C_LIGHT = _C_LIGHT  # momwire#456: one owner, in `momwire._constants`
# EPS0's one owner is `momwire._far_readout` (imported above): the readout
# needs it for the complex dielectric constant and so does this module's
# ANTENNA ENVIRONMENT block — one spelling, not two (momwire#643).

# ``_FIELD_FLOOR2`` (nec2c's ``RDPAT`` blank-column bar) moved to
# ``momwire._far_readout`` with the far-zone readout (momwire#719 U1) and is
# imported above. ``_PRINTED_DUST_FLOOR2`` did not move — it is this
# printout's own departure, not a reading FFLD returns — so this module still
# owns it and the two floors are still "both spelt 1e-20 and NOT the same
# test" (issue #802), pinned apart by ``test_the_two_dust_floors_are_pinned_
# separately``.
#
# ``_PRINTED_DUST_FLOOR2`` (momwire#403, split from ``_FIELD_FLOOR2`` by
# momwire#480) is a deliberate DEPARTURE from nec2c: a value under the floor
# is zeroed before its magnitude/phase columns print, where the oracle prints
# its own rounding dust raw. The dust's digits are the angle of zero — they
# move with process history at the ULP level, which is nondeterminism in a
# printout two of which are asserted byte-identical. Two print paths carry
# it, and both test the PRINTED unit directly (V/m or A/m in the near-field
# table, amps in the connection-point rows) — there is no ``raw2`` rescale on
# these paths, so this floor is in a different basis from ``_FIELD_FLOOR2``
# and its value is derived separately: ~9 orders under the weakest legitimate
# corpus reading on each path (1e-10 V/m vs readings ~1e-1; 1e-10 A vs the
# gyrator's ~1e-7 phantom row). The split exists so a retune arising on the
# RP side — a ``raw2`` convention change, a nec2c parity fix — cannot move
# this bar in a basis where that reasoning does not apply; the coupling test
# in ``test_portal_shared.py`` pins both numbers so any retune has to say
# which floor it means. Nothing downstream can read anything out of 1e-21
# volts but noise, and the differential lane never compares these columns
# against the oracle (only gains, with the -999.99 floor rows skipped), so
# the departure is invisible everywhere except in the printout becoming
# deterministic.
_PRINTED_DUST_FLOOR2 = 1.0e-20

# The ``RP`` modes this engine computes: space wave, linear cliff, circular
# cliff. The dialect refuses the rest by name (spec ``#rp--radiation-
# pattern``); these two are the only modes whose table this module draws
# differently, through the FAR FIELD GROUND PARAMETERS block.
_RP_MODES = frozenset({0, 2, 3})
# ...and the two that consume a second medium, keyed to the word nec2c prints
# in the FAR FIELD GROUND PARAMETERS block.
_CLIFF_KIND = {2: "LINEAR", 3: "CIRCULAR"}

# --------------------------------------------------------------------------
# fixed printout chrome (verbatim from tests/fixtures/nec_portal/*.out)
# --------------------------------------------------------------------------

_BANNER = (
    "",
    "",
    "",
    "                               __________________________________________",
    "                              |                                          |",
    "                              |  NUMERICAL ELECTROMAGNETICS CODE (nec2c) |",
    "                              |   Translated to 'C' in Double Precision  |",
    "                              |__________________________________________|",
    "",
    f"VERSION:{BANNER_VERSION}",
)


def _banner_lines() -> tuple:
    """The process banner, with the basis recorded in the version tail.

    The default basis keeps the exact historical banner (fixture-pinned);
    a non-default one appends its suffix (`+sg` / `+bs1`) so a session
    transcript records which physics answered. Only the PRINTOUT banner —
    the `-version` probe line never changes, since SimNEC Double-parses it.
    A basis selected by a deprecated spelling (momwire#2091) adds
    ``(renamed from <spelling>)`` after the suffix, the one difference
    between its printout and its canonical name's.
    """
    suffix = _active_basis[2]
    note = deprecation_note(_active_basis_spelled)
    if note:
        suffix += f" {note}"
    if not suffix:
        return _BANNER
    return tuple(
        line if not line.startswith("VERSION:") else line + suffix for line in _BANNER
    )


_COMMENTS_HEADER = (
    "                               ---------------- COMMENTS ----------------"
)
# nec2c echoes the card body from column 3 on, after a 30-space indent — so a
# bare `CE` prints 30 spaces and `CE dipole` prints 31 then the text.
_COMMENT_INDENT = " " * 30

_STRUCTURE_HEADER = (
    "                               -------- STRUCTURE SPECIFICATION --------"
)
_STRUCTURE_NOTES = (
    "                                     COORDINATES MUST BE INPUT IN",
    "                                     METERS OR BE SCALED TO METERS",
    "                                     BEFORE STRUCTURE INPUT IS ENDED",
)
_WIRE_TABLE_HEADER = (
    "  WIRE                                                                     "
    "            SEG FIRST  LAST  TAG",
    "   No:        X1         Y1         Z1         X2         Y2         Z2   "
    "    RADIUS   No:   SEG   SEG  No:",
)

_JUNCTIONS_HEADER = (
    "    ---------- MULTIPLE WIRE JUNCTIONS ----------",
    "    JUNCTION  SEGMENTS (- FOR END 1, + FOR END 2)",
)

_SEGMENTATION_HEADER = (
    "                               ---------- SEGMENTATION DATA ----------"
)
_SEGMENTATION_NOTES = (
    "                                        COORDINATES IN METERS",
    "                            I+ AND I- INDICATE THE SEGMENTS BEFORE AND AFTER I",
)
_SEGMENTATION_TABLE_HEADER = (
    "   SEG    COORDINATES OF SEGM CENTER     SEGM    ORIENTATION ANGLES    WIRE"
    "    CONNECTION DATA   TAG",
    "   No:       X         Y         Z      LENGTH     ALPHA      BETA    RADIUS"
    "    I-     I    I+   No:",
)

_FREQUENCY_HEADER = "                               --------- FREQUENCY --------"
_APPROX_INTEGRATION = (
    "                        APPROXIMATE INTEGRATION EMPLOYED FOR SEGMENTS ",
    "                        THAT ARE MORE THAN 1.000 WAVELENGTHS APART",
)

_LOADING_HEADER = "                          ------ STRUCTURE IMPEDANCE LOADING ------"
# nec2c's line after the rows when a segment carries two loads (momwire#1807).
_LOADED_TWICE = (
    "  NOTE, SOME OF THE ABOVE SEGMENTS HAVE BEEN LOADED TWICE - IMPEDANCES ADDED"
)
_LOADING_NONE = "                                 THIS STRUCTURE IS NOT LOADED"
_LOADING_TABLE_HEADER = (
    "  LOCATION        RESISTANCE  INDUCTANCE  CAPACITANCE     IMPEDANCE (OHMS)"
    "   CONDUCTIVITY  CIRCUIT",
    "  ITAG FROM THRU     OHMS       HENRYS      FARADS       REAL     IMAGINARY"
    "   MHOS/METER      TYPE",
)
# The oracle's per-type tail, byte for byte (the pad is baked into the string
# — it is not a uniform %Ns field; see the fixtures).
_LOADING_TYPE_TAIL = MappingProxyType(
    {
        "SERIES": "    SERIES ",
        "PARALLEL": "   PARALLEL",
        # nec2c's per-metre rows (LD 2 / LD 3, momwire#1814)
        "SERIES (PER METER)": "   SERIES (PER METER)",
        "PARALLEL (PER METER)": "   PARALLEL (PER METER)",
        "FIXED IMPEDANCE": "   FIXED IMPEDANCE ",
        "WIRE": "     WIRE  ",
    }
)

_ENVIRONMENT_HEADER = (
    "                            -------- ANTENNA ENVIRONMENT --------"
)
_MATRIX_TIMING_HEADER = (
    "                             ---------- MATRIX TIMING ----------"
)

_AIP_HEADER = "                        --------- ANTENNA INPUT PARAMETERS ---------"
_AIP_TABLE_HEADER = (
    "  TAG   SEG       VOLTAGE (VOLTS)         CURRENT (AMPS)         IMPEDANCE"
    " (OHMS)        ADMITTANCE (MHOS)     POWER",
    "  No:   No:     REAL      IMAGINARY     REAL      IMAGINARY     REAL     "
    " IMAGINARY    REAL       IMAGINARY   (WATTS)",
)

_CURRENTS_HEADER = "                           -------- CURRENTS AND LOCATION --------"
_CURRENTS_NOTE = "                                  DISTANCES IN WAVELENGTHS"
_CURRENTS_TABLE_HEADER = (
    "   SEG  TAG    COORDINATES OF SEGM CENTER     SEGM    ------------- CURRENT"
    " (AMPS) -------------",
    "   No:  No:       X         Y         Z      LENGTH     REAL      IMAGINARY"
    "    MAGN        PHASE",
)

# The charge block, byte for byte out of the oracle. Its indents and column
# spacing are NOT the currents table's — 34/37 against 27/34, "SEG CENTER"
# against "SEGM CENTER", "SEG" against "SEGM" over LENGTH — so it is written
# out rather than derived from the currents header (momwire#652). The DATA
# rows share the currents row's format exactly, which is why `fmt_current_row`
# serves both.
_CHARGE_HEADER = "                                  ------ CHARGE DENSITIES ------"
_CHARGE_NOTE = "                                     DISTANCES IN WAVELENGTHS"
_CHARGE_TABLE_HEADER = (
    "   SEG   TAG    COORDINATES OF SEG CENTER     SEG          CHARGE DENSITY"
    " (COULOMBS/METER)",
    "   No:   No:     X         Y         Z       LENGTH     REAL      IMAGINARY"
    "     MAGN       PHASE",
)

_POWER_HEADER = "                               ---------- POWER BUDGET ---------"

# A network loss this far under the input power is the RESIDUAL, not a
# dissipation: `NETWORK LOSS` is what the source delivered less what crossed
# the gaps, so a lossless line reports the difference of two equal numbers and
# lands on ±1e-19 — printing as `0.0000E+00` or `-8.6736E-19` depending on the
# BLAS thread count (measured: 8 runs against 4 out of 12, momwire#456 phase
# C). The bar is `momwire.networks`' own: `NetworkReducer.excited_state` snaps
# its lossless power budget at exactly this ratio and for exactly this reason,
# and the two numbers describe the same physics, so they agree on where noise
# stops. Seven orders of clearance measured — `dipole_tl_shunt_crossed`'s
# genuinely lossy shunt stubs report 21 % of the input power.
_NETWORK_LOSS_FLOOR = 1e-9

# A charge this far under the table's largest is the RESIDUAL of a value that
# is zero by symmetry, not a charge: the centre segment of a centre-fed dipole
# with an odd count carries dI/ds = 0 exactly, and reading it off the basis
# returns the solve's round-off — printed to five figures WITH a phase, so
# `2.5492E-19 ... 18.248` in one process and `1.6824E-26 ... 43.749` in the
# next. The served == stock oracle and the warm == cold oracle both read that
# as a different answer (main went red on `dipole_pq_charges` at a docs-only
# commit, two commits AFTER momwire#808's fill move had already passed the
# same lane: the residual of a symmetry zero simply differs between two
# processes of one build, and surfaced by luck — momwire#809's class, not a
# triggering change. Same rule as the two snaps above: never print the angle
# of zero). Measured:
# the residual is 6e-9 of the table maximum in the stock engine's own printout
# and 1e-15 here; a genuine charge is O(1) of it. Seven orders of clearance
# on each side of the bar.
_CHARGE_RESIDUAL_FLOOR = 1e-8

# The currents table's twin of the floor above (momwire#2240). Read at the
# segment centre, a current that is zero there (the open port of an all-zero
# NT, a symmetry zero) returns the solve's round-off: 4e-16 of the table
# maximum on `dipole_nt_all_zero` (nec2c prints 1.5E-17 there), with a sign
# and phase that differ between the Python launcher and the standalone
# executable. A genuine current is not near it: the smallest real ones are
# pinned phantom segments, I = V / 1e10, which under a 1 V drive is 1e-8 of a
# 10 mA table maximum and 1e-10 of a 1 A one. Under the floor a current prints
# exactly 0+0j.
_CURRENT_RESIDUAL_FLOOR = 1e-13

# The two network blocks (momwire#456 phase C), byte for byte out of
# dipole_tl_shunt_crossed.out — the one committed fixture that prints both row
# kinds.  ``NETWORK DATA`` carries ONE banner and then a per-kind table header;
# the header is re-emitted when the row kind changes, and only then (measured:
# a STRAIGHT line followed by a CROSSED one prints one header, not two).
_NETWORK_DATA_HEADER = (
    "                                            ---------- NETWORK DATA ----------"
)
_NETWORK_TL_TABLE_HEADER = (
    "  -- FROM -  --- TO --      TRANSMISSION LINE        --------- SHUNT"
    " ADMITTANCES (MHOS) ---------   LINE",
    "  TAG   SEG  TAG   SEG    IMPEDANCE      LENGTH     ----- END ONE -----   "
    "   ----- END TWO -----   TYPE",
    "  No:   No:  No:   No:         OHMS      METERS      REAL      IMAGINARY  "
    "    REAL      IMAGINARY",
)
_NETWORK_NT_TABLE_HEADER = (
    "  -- FROM -  --- TO --            -------- ADMITTANCE MATRIX ELEMENTS"
    " (MHOS) ---------",
    "  TAG   SEG  TAG   SEG   ----- (ONE,ONE) ------   ----- (ONE,TWO) -----  "
    " ----- (TWO,TWO) -------",
    "  No:   No:  No:   No:      REAL      IMAGINARY      REAL     IMAGINARY  "
    "     REAL      IMAGINARY",
)

_NETWORK_EXCITATION_HEADER = (
    "                          --------- STRUCTURE EXCITATION DATA AT NETWORK"
    " CONNECTION POINTS --------"
)
# One column MORE of padding than `_AIP_TABLE_HEADER` in three places — the
# two tables are neighbours in the printout and are NOT the same bytes, which
# is exactly the sort of near-miss a copy would introduce silently.
_NETWORK_EXCITATION_TABLE_HEADER = (
    "  TAG   SEG       VOLTAGE (VOLTS)          CURRENT (AMPS)         IMPEDANCE"
    " (OHMS)       ADMITTANCE (MHOS)     POWER",
    "  No:   No:     REAL      IMAGINARY     REAL      IMAGINARY     REAL      "
    "IMAGINARY     REAL      IMAGINARY   (WATTS)",
)

# ---------------------------------------------------------------------------
# unit 3 chrome — copied byte for byte out of dipole_nt_network.out,
# dipole_rp_pattern.out, dipole_ne_nearfield.out and dipole_nh_nearfield.out.
# ---------------------------------------------------------------------------

_PATTERN_HEADER = (
    "                             ---------- RADIATION PATTERNS -----------"
)
# Printed by ``RDPAT`` ahead of the pattern banner whenever the RP mode is > 1,
# on the POWER BUDGET block's 31-column indent rather than the pattern's 29.
_FAR_FIELD_GROUND_HEADER = (
    "                               ------ FAR FIELD GROUND PARAMETERS ------"
)
_PATTERN_TABLE_HEADER = (
    " ---- ANGLES -----     ----- POWER GAINS -----       ---- POLARIZATION ----"
    "   ---- E(THETA) ----    ----- E(PHI) ------",
    "  THETA      PHI       VERTC    HORIZ    TOTAL       AXIAL      TILT  SENSE"
    "   MAGNITUDE    PHASE    MAGNITUDE     PHASE",
    " DEGREES   DEGREES        DB       DB       DB       RATIO   DEGREES        "
    "    VOLTS/M   DEGREES     VOLTS/M   DEGREES",
)
_PATTERN_TIME = "    Radiation Compute Time 0"

_NEAR_E_HEADER = "                             -------- NEAR ELECTRIC FIELDS --------"
# NOTE the magnetic banner is NOT the electric one with a word swapped: the
# indent and the trailing dash run both differ. Both arm the same
# WAITINGFORMETERSMETERSMETERS state, so the difference is cosmetic — but it is
# still bytes, and bytes are the contract.
_NEAR_H_HEADER = (
    "                                   -------- NEAR MAGNETIC FIELDS ---------"
)
_NEAR_E_TABLE_HEADER = (
    "     ------- LOCATION -------     ------- EX ------    ------- EY ------"
    "    ------- EZ ------",
    "      X         Y         Z       MAGNITUDE   PHASE    MAGNITUDE   PHASE"
    "    MAGNITUDE   PHASE",
    "    METERS    METERS    METERS     VOLTS/M  DEGREES    VOLTS/M   DEGREES"
    "     VOLTS/M  DEGREES",
)
_NEAR_H_TABLE_HEADER = (
    "     ------- LOCATION -------     ------- HX ------    ------- HY ------"
    "    ------- HZ ------",
    "      X         Y         Z       MAGNITUDE   PHASE    MAGNITUDE   PHASE"
    "    MAGNITUDE   PHASE",
    "    METERS    METERS    METERS      AMPS/M  DEGREES      AMPS/M  DEGREES"
    "      AMPS/M  DEGREES",
)
_NEAR_FIELD_TIME = "    Near Field Compute Time 0"

# Elements per momwire mesh segment when evaluating a near field: the one
# constant every seam's near field resamples at (`momwire._near_readout`).
_NEAR_FIELD_SUBDIV = NEAR_FIELD_SUBDIV

# Reversed by issue #829 on Ward's explicit sanction (his 2026-08-08 reply):
# refusals used to hide behind this prefix specifically to AVOID tripping
# Execute's `"NEC ERROR (1)"` warning frame (grammar doc §8 — the frame fires
# on token 0 being exactly `ERROR:`, an equality test, not a substring one).
# Ward said the frame "should be fine" and that he intends to make the reader
# bail on it, so every refusal now leads with an `_ERROR_TOKEN` line to fire
# that frame today and anchor his future bail-fix tomorrow. This prefix stays
# as the line right after it: it is not our own invention but the oracle's
# own genuine stdin-EOF string (§8, "Oracle-side error strings observed"),
# so keeping it gives grep a byte-identical, oracle-shaped needle for "this
# was our engine's refusal" without colliding with the new warning token.
_ERROR_TOKEN = "ERROR: "
_ERROR_PREFIX = "ERROR-NEC2C: "


def _append_error(out: list[str], exc: BaseException) -> None:
    """Append the two-line refusal frame and nothing else.

    Line 1 is what SimNEC's ``Execute.processResponse`` keys on — token 0
    exactly ``ERROR:`` trips the ``"NEC ERROR (1)"`` warning and (today)
    keeps parsing; Ward's planned reader fix anchors to the same token.
    Line 2 repeats the message under the oracle's own ``ERROR-NEC2C:``
    shape for our tests/logs to grep. Every caller still appends the ``NX``
    echo itself — that sentinel is mandatory on every path, see
    ``PortalError``'s docstring, or SimNEC blocks in ``readLine()`` forever.
    """
    detail = str(exc)
    out.append(f"{_ERROR_TOKEN}{detail}")
    out.append(f"{_ERROR_PREFIX}{detail}")


class PortalError(Exception):
    """A deck this build cannot run. Reported on the error path, never fatal:
    the daemon still emits the NX sentinel so the Java side does not block."""


# What a caller catches to mean "the DECK is at fault, not the code". The
# dialect's own refusals arrive as ``momwire.deck.DeckError`` (a ValueError
# subclass carrying the spec's message verbatim); the portal's own — the
# handful of refusals that are about the PRINTOUT rather than the physics —
# arrive as :class:`PortalError`. Both take the same two-line error frame.
_DECK_REFUSALS = (PortalError, DeckError)


# --------------------------------------------------------------------------
# cards
# --------------------------------------------------------------------------
#
# Card TOKENIZATION and every dialect refusal now belong to ``momwire.deck``
# (#846 phase II): ``parse_card`` above is momwire's, and the refusal table —
# ``TL``/``NT`` by name, ``GA``/``GH``, ``SP``/``SM``, the ``EX`` type gate,
# the ``RP`` mode gate, ``GN``'s radial screens, the ``LD`` types and ranges,
# ``IS``'s four cases — is the normative grammar's, published at
# momwire.dev/reference/deck-grammar-nec2. This module frames those messages;
# it no longer writes them.

# Cards echoed inside STRUCTURE SPECIFICATION rather than as DATA CARD lines.
# The dialect's geometry is GW with GM / GS / GX / GR transforms and the GE
# terminator; the nec2 dialect refuses GA/GH by name upstream, and only the
# nec4 one (momwire#1592: NEC-4.2's arc and helix) lets them reach here. GX
# and GR joined when momwire#415 served them — a geometry card echoing as a
# DATA CARD line would diverge from nec2c's printout, which the #415
# differential fixtures pin.
_GEOMETRY_CARDS = frozenset({"GW", "GA", "GH", "GM", "GS", "GX", "GR", "GE"})

# Cards that RUN the pending excitation group. ``RP``/``NE``/``NH`` are not
# just report requests: nec2c executes on reading them and then prints their
# table after the power budget, which is why ``dipole_rp_pattern.out`` echoes
# EX / FR / RP, runs, and only then echoes the trailing ``XQ`` — an ``XQ`` with
# nothing new since the last execution prints only its echo. An ``RP``/``NE``/
# ``NH`` there prints one more table of that run under its echo (momwire#1611,
# `_further_table`).
_EXECUTE_CARDS = frozenset({"XQ", "RP", "NE", "NH"})

# Cards that end a deck body. The framing caller normally splits on them
# before this module sees anything, but a body that still carries one stops
# here exactly where the dialect parser stops.
_TERMINATORS = frozenset({"NX", "EN"})

# Which cards REBUILD THE OPERATOR between two execute cards is the DIALECT's
# question, and ``momwire.deck`` answers it: ``ExecuteGroup.refilled_partial``
# is set by any of its ``_nec2._OPERATOR_CARDS`` (``GN``, ``EK``) and read
# straight off the model here (momwire#370). The portal kept its own copy of
# that set until then, and two readers of one rule is exactly the drift the
# double parse is meant to avoid — the oracle measurements that justify the
# membership live with the set, in the dialect.
#
# What stays here is the PRINTOUT's half: the oracle answers a partial refill
# with the LOADING / ENVIRONMENT / MATRIX TIMING sections and no FREQUENCY
# block (fixtures ``dipole_ek_rearm``, ``dipole_gn_rearm``), which is what
# :attr:`ExecuteGroup.refilled_partial` below drives.


# ``Ground`` moved to ``momwire._far_readout`` with the far-zone readout
# (momwire#719 U1) and is imported above; it stayed dialect-neutral even
# where it lived here (its docstring already said "reduced to what both the
# printout and momwire need"), so the move changed nothing about it.


@dataclass(frozen=True)
class SecondMedium:
    """NEC-2's *additional ground parameters*: a SECOND ground medium and the
    edge where medium 1 stops.

    **What the card is.** Four real fields, and — measured against the oracle
    — nothing else. The four integer columns of the echo are read as integers
    and used by nothing; a bare ``GD`` echoes four zero integers and six zero
    reals and runs the deck exactly as a fully populated one does.

    **Which card carries it.** ``GD`` is the obvious one, and the only one
    ``nec2/NECSource`` writes. It is not the only one that works: a ``GN``
    whose ``NRADL`` count is zero carries the same four values in ``F3``-``F6``
    and NEC's card reader writes them into the same four ``/FPAT/`` slots
    (``nec2dx.f`` main program, the ``GN`` branch at label 23 vs the ``GD``
    branch at label 34), so a deck can state a whole cliff without ever
    sending a ``GD``. Both routes land here, and a
    later card overwrites an earlier one exactly as it does in the oracle.

    ==========  =========================================================
    field       meaning
    ==========  =========================================================
    ``F1``      ``EPSR2`` — relative dielectric constant of medium 2
    ``F2``      ``SIG2`` — conductivity of medium 2, mhos/metre
    ``F3``      ``CLT`` — distance from the origin to the edge where the
                two media join (the cliff's EDGE DISTANCE)
    ``F4``      ``CHT`` — the drop from medium 1's surface to medium 2's,
                signed: POSITIVE = the far side is lower (``FFLD`` adds the
                extra image path ``2·CHT·cosθ`` as a lag; isolated by the
                ``mininec_vertical_rp3_ch`` fixture, momwire#487)
    ==========  =========================================================

    The readings come from the oracle's own printout, not from a manual: a
    deck carrying ``GD 0 0 0 0 5. .001 20. -2.`` under ``RP 2`` prints

    .. code-block:: text

                                       --- LINEAR CLIFF ---
                                       EDGE DISTANCE=     20.00 METERS
                                              HEIGHT=     -2.00 METERS
                                       --- SECOND MEDIUM ---
                                       RELATIVE DIELECTRIC CONST=      5.000
                                             GROUND CONDUCTIVITY=      0.001 MHOS

    which names all four fields in card order.

    **Why it had to land.** SimNEC's EZNEC-derived examples — ``Cardioid
    (EZNEC).ssn``, ``4-square (EZNEC).ssn`` — carry a ``GD`` and ``NECSource``
    forwards it verbatim, so refusing the card failed those decks outright and
    SimNEC fabricated readouts from the failure (R = 0, X = 0; the same shape
    of live failure the ``EK`` card caused, grammar doc §17).

    **What it changes outside the far field: nothing.** No ``DATA CARD`` line
    beyond its own echo, no line in the ``ANTENNA ENVIRONMENT`` block — not
    even under ``GN 2``, where a second medium might plausibly have announced
    itself — and no change to any number in the matrix path. Fixtures
    ``dipole_gd_second_medium`` and ``dipole_gd_cliff_sommerfeld`` are
    ``dipole_pec_ground`` and ``dipole_sommerfeld_ground`` plus one card, and
    the only differences in either printout are the echo itself and the
    ordinals it shifts. NEC-2 uses the second medium in the FAR FIELD alone;
    the moment method never sees it, so every impedance and every segment
    current is the flat-ground one.

    It is also **not an arming card**: measured on the oracle, ``... XQ / GD
    2 0 0 0 13. .005 0. 0. / XQ`` prints one block, not two. A ``GD`` alone
    does not make the next execute card a real run.

    **Where it does bite: the ``RP`` card's cliff modes.** The far field
    reaches this record only through ``RP 2`` and ``RP 3`` (and the screen
    combinations 5 and 6, which this engine refuses for the screen's sake, not
    the cliff's). Measured both ways on the oracle:

    * under ``RP 0`` the ``RADIATION PATTERNS`` table is byte-identical with
      and without the card — the property ``dipole_gd_*`` still pins;
    * under ``RP 2`` and ``RP 3`` it is not: a ``FAR FIELD GROUND PARAMETERS``
      block appears and the gains move by several dB at grazing angles.

    Those two modes were refused outright until issue #802, which is what made
    accepting the card safe in the first place. They now run —
    :func:`_cliff_image_moments` implements the medium selection — so this
    record is load-bearing rather than a receipt, and the honesty argument has
    moved from "we are never asked" to "we answer it the way ``FFLD`` does".

    **The commonest shape that arrives here: a medium under a perfect
    ground.** ``GN 1`` + ``GD`` is not a cliff a frontend meant — it is how
    both of them spell MININEC-type ground (4nec2 manufactures it from its own
    ``GN 3``, 41 models in its bundle; EZNEC writes the media payload) — and
    NEC-2 has no such ground: ``RP 0`` and a request-less ``XQ`` never read
    the record, so the deck runs as plain perfect ground. That is measured,
    not assumed: fixtures ``mininec_gp80_seam`` (4nec2's own emitted deck,
    verbatim), ``mininec_vertical_rp0`` and ``dipole_gd_second_medium`` carry
    the oracle's own printout for it — ``PERFECT GROUND`` banner, the ``GD``
    echo the card's only trace. So this record is carried and not consulted
    there, and the far field the frontend means is the one it asks for
    explicitly, in ``RP 2``/``RP 3``. momwire#458 refused the pairing on the
    argument that answering it silently substitutes a half-space; momwire#487
    measured the oracle and inverted that — perfect-ground physics IS the
    reference engines' answer here — and the pairing is served letter-
    faithfully (decision record ``docs/design/mininec-ground-idiom.md``).
    """

    eps_r2: float = 0.0
    sigma2: float = 0.0
    edge_distance: float = 0.0  # CLT
    height: float = 0.0  # CHT

    @classmethod
    def from_model(cls, second) -> SecondMedium | None:
        """The printout's view of ``DeckModel.second_medium``.

        Which card carried it — ``GD``, or a ``GN`` whose ``NRADL`` is zero —
        is the dialect's business; by the time it reaches here it is four
        numbers and the question of which cliff mode reads them.
        """
        if second is None:
            return None
        return cls(second.eps_r, second.sigma, second.edge_distance, second.height)


@dataclass(frozen=True)
class PrintControl:
    """One ``PT`` card: which ``CURRENTS AND LOCATION`` rows get printed.

    SimNEC only ever emits ``PT`` around a plane-wave run — the
    ``planeWaveExcitation`` branch of ``nec2/NECSource.constructNECFile``
    writes ``EX 1 …``, ``PT -1``, ``XQ``, ``PT -2`` — which made it look
    entangled with an excitation this engine does not model. It is not. The
    card is a persistent toggle on ONE table, and every other section is
    untouched. Measured against the oracle, form by form:

    ``PT -1``
        the whole ``CURRENTS AND LOCATION`` section disappears — banner, note,
        blank, both column-header lines and every row
        (fixture: ``dipole_pt_toggle``).
    ``PT -2``
        restores the table. It is a state change, not a per-run flag: the
        toggle holds across execute cards until another ``PT`` moves it.
    ``PT 0 <tag> <first> <last>``
        keeps the table and prints only those segments, addressed exactly as
        an ``EX`` card addresses one — tag-relative, ``tag = 0`` meaning
        absolute segment numbers. ``PT 0 1 0 0`` and ``PT 0 2 0 0`` both print
        everything, so an all-zero range is "no restriction" rather than "no
        rows" (fixture: ``dipole_pt_segment_range``).
    ``PT 1`` / ``PT 2`` / ``PT 3``
        stock NEC-2's receiving-pattern and normalised-current formats. This
        ae6ty build prints the ordinary full table for all three — diffed
        against the same deck without the card, byte for byte — so they are
        read here as "no restriction" too.
    """

    flag: int
    tag: int = 0
    first: int = 0
    last: int = 0

    @classmethod
    def from_card(cls, card: Card) -> PrintControl:
        return cls(card.i(0), card.i(1), card.i(2), card.i(3))

    @property
    def suppressed(self) -> bool:
        """No ``CURRENTS AND LOCATION`` section at all — banner and rows.

        Two forms, and the second is momwire#655. ``PT -1`` is the documented
        toggle. A POSITIVE flag carrying a real ``first`` also empties the
        section: measured, ``PT 1 1 2 4`` / ``PT 2 1 2 4`` / ``PT 3 1 2 4`` /
        ``PT 1 0 2 4`` / ``PT 1 1 2 0`` / ``PT 1 1 3 3`` all print no section,
        while the same flags WITHOUT a first print the full table.

        Negative flags other than -1 do not: ``PT -2 1 2 4`` and
        ``PT -3 1 2 4`` both print everything, so this is `flag > 0` and not
        "any nonzero flag".
        """
        return self.flag == -1 or (self.flag > 0 and self.first != 0)

    @property
    def restricted(self) -> bool:
        """True for the ``PT 0`` form with a real range on it.

        ``first`` is the switch, not ``first or last`` (momwire#655): the
        oracle prints the FULL table for ``PT 0 1 0 4``, so a ``last`` with no
        ``first`` restricts nothing. See :meth:`row_range` for what a zero
        ``last`` then means.
        """
        return self.flag == 0 and self.first != 0

    @property
    def row_range(self) -> tuple[int, int]:
        """``(first, last)`` for a restricted card, with the oracle's default.

        ``last = 0`` means "just ``first``", not "to the end": ``PT 0 1 2 0``
        prints segment 2 alone (measured). Only meaningful when
        :attr:`restricted`.
        """
        return self.first, self.last or self.first


@dataclass(frozen=True)
class ChargePrintControl:
    """One ``PQ`` card: whether a run prints ``CHARGE DENSITIES``, and which
    rows (momwire#652).

    A sibling of :class:`PrintControl` rather than a reuse of it, because the
    two cards agree on less than they look like they do. Measured against the
    oracle (``5b4az.ae6ty.1.23``) on a 5-segment dipole, form by form:

    *no ``PQ`` card at all*
        no charge table. The report is OFF by default, which is the opposite
        of ``PT``'s table and the reason this class defaults to absent rather
        than to a permissive row.
    ``PQ -1``
        suppressed. The same flag ``PT`` suppresses on — and the only negative
        one that does: ``PQ -2`` PRINTS, so "negative suppresses" is wrong even
        though the card's documented default state is "negative".
    ``PQ -2`` / ``PQ 0`` / ``PQ 1`` / ``PQ 2``
        the full table.
    ``PQ <flag> <tag> <first> <last>`` with a real range
        restricted to that range, for EVERY flag that prints — ``PQ 0 1 2 4``
        and ``PQ 1 1 2 4`` both print segments 2-4. This is where the two
        cards genuinely part company: the same shape on ``PT`` prints NOTHING
        (momwire#655), so :attr:`restricted` here cannot be ``PrintControl``'s.
        An all-zero range is "no restriction", as it is on ``PT``.

    It is a persistent TOGGLE, like ``PT`` and for the same reason: measured
    over two ``FR``/``XQ`` pairs, one ``PQ 0`` ahead of both prints two charge
    blocks, and a ``PQ -1`` between them prints one.
    """

    flag: int
    tag: int = 0
    first: int = 0
    last: int = 0

    @classmethod
    def from_card(cls, card: Card) -> ChargePrintControl:
        return cls(card.i(0), card.i(1), card.i(2), card.i(3))

    @property
    def prints(self) -> bool:
        return self.flag != -1

    @property
    def restricted(self) -> bool:
        """True whenever a printing card carries a real range — any flag."""
        return self.prints and bool(self.first or self.last)


@dataclass(frozen=True)
class Multiprocessing:
    """One ``MP`` card: the ae6ty engine's multicore hint. Echoed, then ignored.

    **What the card is.** ``MP <#Proc> <blockSize>`` — two INTEGER fields, and
    nothing else; a fractional one is refused by the oracle
    (``NON-NUMERICAL CHARACTER '.' IN INTEGER FIELD``) and is refused here.
    ``nec2/NECSource.constructNECFile`` writes it as ``"MP %d %d\\n"`` from
    ``NEC2PortalDialog.getMPInfo()[1:]`` — the last two fields of the
    ``necMP #segs #Proc blockSize`` preference, default ``256 16 32``.

    **When SimNEC emits it.** Automatically, and on structure SIZE alone:
    ``constructNECFile`` accumulates ``Wire.numSegments`` over
    ``Task.allWiresForNEC()`` and appends the card — immediately before the
    ``FR`` — when that total reaches ``getMPInfo()[0]`` and the selected engine
    is ``NECEngine.NEC2C``. No user ever asks for it, so any array past 256
    segments simply arrives carrying one. That is why refusing it was not
    tenable: it made the portal fail on exactly the decks worth running.

    **What it changes in the printout.** One line, at column 0, straight after
    the ``ANTENNA ENVIRONMENT`` block and followed by one extra blank —
    ``MP: multiProcessor <#Proc> <blockSize>`` — printed only when the card
    actually asks for parallelism (``MP 1 32`` and ``MP 0 0`` echo and say
    nothing; see :meth:`parallel` for the exact, slightly odd, test).
    It reprints in every block that rebuilds the matrix,
    so an ``FR`` sweep shows it once per frequency. Everything else in the
    printout is byte identical: the fixtures ``dipole_mp_multiprocessor`` and
    ``dipole_mp_single_process`` are ``dipole_free_space``'s geometry, and the
    only other differences are the card echo and the ordinals after it.

    **Why ignoring #Proc and blockSize is correct.** The card describes how the
    ORACLE fills and factors its matrix; it is not physics, and it cannot be —
    the printed numbers are identical with and without it. momwire's
    parallelism is decided elsewhere and earlier: the BLAS/OpenMP pools behind
    numpy, scipy and pynec_accel are configured once per process at import time
    via ``threadpoolctl`` (see ``web/server.py``'s thread-policy block and
    issue #377 — env pins set after the package ``__init__`` are already too
    late, because every pool snapshots its environment at load). A per-deck
    card arriving on stdin cannot reach back into that decision, and honouring
    it would mean re-limiting live pools mid-solve for a hint the sender did
    not mean as a request. It is advisory: we say we saw it, and solve the way
    the process was configured to solve.

    A hostile field is still harmless here. ``MP -3 -9`` makes the oracle
    itself hang forever (measured: SIGTERM at 25 s); this engine just echoes it
    and carries on, which is the difference between a stalled SimNEC and a
    printout.
    """

    processors: int
    block_size: int

    @classmethod
    def from_card(cls, card: Card) -> Multiprocessing:
        # A fractional field is NEC's own integer-reader error and the
        # dialect refuses it before this card is ever echoed, so the two
        # fields are integers by the time they reach the printout.
        return cls(card.i(0), card.i(1))

    @property
    def parallel(self) -> bool:
        """The exact condition under which the oracle prints its advisory.

        Not ``>= 2``: ``MP -1 32`` and ``MP -3 -9`` print it too. The measured
        set is ``{0, 1} -> silent, everything else -> printed``, which is what
        a C ``if (nproc > 1)`` on an UNSIGNED field does — and the same
        unsigned reading is the likeliest cause of the infinite spin a negative
        field sends the oracle into.
        """
        return self.processors not in (0, 1)

    def line(self) -> str:
        return f"MP: multiProcessor {self.processors} {self.block_size}"


@dataclass
class ExecuteGroup:
    """One execute card's worth of state: the sources armed when it fired, and
    the frequency card in force. NEC clears the source list at every execute
    card, which is why ``two_source_sensor_lines`` drives the same segment
    twice with different voltages and ``jar_testdeck``'s second group shows one
    row."""

    sources: tuple[tuple[int, int, complex], ...]  # (tag, seg, voltage)
    freqs_mhz: tuple[float, ...]
    # True when an FR card was read since the previous XQ. The oracle prints
    # the FREQUENCY / STRUCTURE IMPEDANCE LOADING / ANTENNA ENVIRONMENT /
    # MATRIX TIMING preamble only when it rebuilds the matrix, so a second XQ
    # under the same FR emits ANTENNA INPUT PARAMETERS straight away
    # (fixture: two_source_sensor_lines, two XQs under one FR card). Our
    # cached factorisation makes that the honest report as well.
    refilled: bool = True
    # The ``RP``/``NE``/``NH`` card that fired this group, if any. Its table is
    # printed after the power budget; a plain ``XQ`` leaves it None.
    report: Card | None = None
    # The ``MP`` card in force when this group fired. Carried per group rather
    # than per deck because the advisory line is printed inside the refill
    # preamble: an ``MP`` read after an execute card must not retro-annotate
    # the block before it.
    mp: Multiprocessing | None = None
    # The ``PT`` card in force when this group fired — per group for the same
    # reason, and because ``PT`` is a TOGGLE: ``dipole_pt_toggle`` suppresses
    # the first run's table and restores the second's from one deck.
    pt: PrintControl | None = None
    # The ``PQ`` card in force when this group fired — per group, and a toggle,
    # for exactly ``PT``'s reasons above. ``None`` is "no card seen", which is
    # the OFF state: unlike ``PT``'s table, the charge report does not exist
    # until a card asks for it (momwire#652).
    pq: ChargePrintControl | None = None
    # EK in force when this group fired. HONOURED since issue #849 (momwire
    # 0.26.0): the solver this group is answered from is built with
    # `extended_kernel=True`, the same O(a²) on-axis tube expansion NEC's card
    # asks for. It was advisory before that — momwire had no extended kernel to
    # switch to — which is why it is per GROUP rather than per deck: the
    # printout always had to distinguish the two, and now the operator does
    # too (`DeckSolver.at` keys its per-frequency fill on the kernel as well).
    #
    # The refilled preamble must announce it exactly as the oracle does — and
    # only there: an EK between two XQs re-arms execution without a refill, and
    # the oracle prints no announcement for it (measured: XQ / EK / XQ shows
    # two AIP sections, one preamble, zero announcements).
    ek: bool = False
    # An operator card between two execute cards refills the matrix WITHOUT a
    # new FR: the oracle then prints the LOADING / ENVIRONMENT / MATRIX TIMING
    # part of the preamble but no FREQUENCY block and no kernel announcement
    # (fixtures dipole_ek_rearm, dipole_gn_rearm). Advisory refill for us —
    # the cached factors are already momwire's — but the printout must walk
    # the same sections. Taken verbatim from the model: the dialect decides
    # which cards rebuild the operator (momwire#370).
    refilled_partial: bool = False
    # The ENVIRONMENT in force when this group fired, in momwire's own
    # vocabulary — the ground the ANTENNA ENVIRONMENT block names and the
    # operator is filled over, plus the second medium a cliff-mode pattern
    # reads. Per group because ``GN`` re-arms (#933): a deck may run once in
    # free space and once over ground, and the oracle answers each group over
    # the ground the cards had reached.
    #
    # ``momwire.deck``'s ``ExecuteGroup`` carries this per group as of
    # momwire#370, so it is READ off the model rather than recovered. The
    # portal re-parsed the deck prefix ending at each execute card until then,
    # which was correct and O(groups·deck) and grew a second reader of the
    # ``GN``/``GD`` rules alongside the dialect's.
    environment: Environment = field(default_factory=Environment)
    # The ``LD`` cards in force when this group fired, for the LOADING table
    # this group's preamble prints (momwire#1069): ``LD`` arms and ``LD -1``
    # clears, so a deck that runs bare and then loaded prints THIS STRUCTURE
    # IS NOT LOADED for its first group and the table for its second. Which
    # loads the solve STAMPS is the model's ``ExecuteGroup.loads``, read off
    # the dialect rather than re-derived from these cards.
    loads: tuple[Card, ...] = ()

    @property
    def ground(self) -> Ground:
        """The printout's view of :attr:`environment`'s ground."""
        return Ground.from_model(self.environment.ground)

    @property
    def second_medium(self) -> SecondMedium | None:
        """The printout's view of :attr:`environment`'s second medium."""
        return SecondMedium.from_model(self.environment.second_medium)


@dataclass
class PortalDeck:
    """A deck body (everything up to, not including, its ``NX``).

    Two readings of the same cards live side by side here, and the split is
    deliberate (#846 phase II, design doc §7):

    * :attr:`model` is ``momwire.deck``'s — the dialect-neutral
      :class:`~momwire.deck.model.DeckModel` that decides what gets SOLVED:
      wires, feeds, loads, ground, and one entry per execute card saying
      whether it ran and at which frequencies. Every dialect refusal is its.
    * everything else is the PRINTOUT's — the cards as written, in the order
      the ``DATA CARD No:`` echo needs them, and the per-group print state
      (which report card fired, which ``MP``/``PT`` was in force) that the
      model deliberately does not carry, because a card ordinal is not part
      of a solver's vocabulary.

    The two readings must agree about arming, frequencies and drive, and
    ``test_nec_portal.py::test_the_portal_and_the_dialect_agree_*`` is the
    proof, run over every deck in the corpus.
    """

    comments: tuple[str, ...] = ()
    geometry: tuple[Card, ...] = ()
    data_cards: tuple[Card, ...] = ()
    # One entry per EXECUTE card in ``data_cards`` order; None marks an execute
    # card that ran nothing (a bare ``XQ`` trailing an ``RP``/``NE``/``NH``).
    groups: tuple[ExecuteGroup | None, ...] = ()
    loads: tuple[Card, ...] = ()
    ground: Ground = field(default_factory=Ground)
    # The deck's ``GD`` card, if it carried one. Kept so the deck is a full
    # record of what arrived; it moves no number here (see :class:`SecondMedium`).
    second_medium: SecondMedium | None = None
    ground_plane_flag: bool = False
    # ``GE``'s sign: a positive flag asks for the ground-contact current
    # expansion, and the printout says so twice — the interpolation banner
    # under STRUCTURE SPECIFICATION and the connection column of a segment
    # whose end stands on the plane.
    ground_plane_interpolates: bool = False
    quiet: bool = False
    reduced_field: int | None = None
    # momwire's own reading of the same deck: what gets solved, and the
    # geometry underneath it (the flat NEC wire list, the tags, and the
    # ``(tag, segment)`` resolver every table in the printout is addressed by).
    model: object | None = None
    structure: object | None = None


def parse_deck(body: str, dialect: str = "nec2") -> PortalDeck:
    """A deck body's cards, grouped the way the engine executes them.

    ``momwire.deck.parse`` reads the deck first and owns every refusal: this
    function only ever sees a deck the dialect will run, so it carries no
    error path of its own beyond the tokenizer's. What it adds is the
    printout's view — the card echo, the geometry rows, and the per-group
    report/MP/PT state — plus the two things the model cannot express:

    * the group's ``EX`` addresses as ``(tag, segment)`` pairs, because the
      ``ANTENNA INPUT PARAMETERS`` table is addressed in NEC's terms and
      because a source explicitly driven at 0 V is a printed row while an
      undriven port is not — a distinction a voltage vector cannot make;
    Everything the model DOES express is read off it rather than re-derived:
    which execute cards ran, each group's frequency list and kernel, its
    ``refilled``/``refilled_partial`` shape, and the environment in force at
    its execute card (momwire#370 — a ``GN`` between two execute cards arms,
    so a group's ground is not always the deck's).

    ``dialect`` is the front end that reads the deck: ``"nec2"`` for this
    portal, ``"nec4"`` for the EZNEC NEC-4.2 slot (momwire#1295), whose cards
    are NEC-2's with the deltas `momwire.deck._nec4` lists.  The walk below is
    the same for both — an ``EX 6`` records its set current where an ``EX 0``
    records its volts, and the model's ``current_feeds`` says which is which.
    """
    # The model and the geometry from the one read (momwire#1929): the
    # dialect's reader builds the flat NEC geometry on its way to the model,
    # with its own builders (the nec4 one's GA, GH and CW), from the same
    # geometry cards the walk below collects, so a second `build_geometry`
    # here was the same structure built twice.
    model, structure = parse_with_structure(body, dialect=dialect)
    # NEC-4.2's catenary is a wire card of the nec4 dialect only (momwire#1697).
    geometry_cards = _GEOMETRY_CARDS | {"CW"} if dialect == "nec4" else _GEOMETRY_CARDS

    comments: list[str] = []
    geometry: list[Card] = []
    data_cards: list[Card] = []
    groups: list[ExecuteGroup | None] = []
    loads: list[Card] = []
    sources: list[tuple[int, int, complex]] = []
    multiprocessing: Multiprocessing | None = None
    print_control: PrintControl | None = None
    charge_control: ChargePrintControl | None = None
    sources_stale = False
    # The dialect's run of LD cards (momwire#1812, `deck._nec2._ld_run_open`):
    # the comment cards never reach the test below, and keep a run open.
    ld_run_open = False
    ld_run_transparent = _LD_RUN_TRANSPARENT | ({"EK"} if dialect == "nec4" else set())

    for line in body.splitlines():
        card = parse_card(line)
        if card is None:
            continue
        if card.mnemonic in _TERMINATORS:
            break
        if card.mnemonic in ("CM", "CE"):
            comments.append(card.text)
            continue
        if card.mnemonic in geometry_cards:
            geometry.append(card)
            continue
        data_cards.append(card)
        opens_a_run = card.mnemonic == "LD" and not ld_run_open
        if card.mnemonic not in ld_run_transparent:
            ld_run_open = card.mnemonic == "LD"
        if card.mnemonic == "LD":
            # The loading table echoes the cards in force, and ``LD -1``
            # nullifies every load read so far — the dialect's own rule, and
            # only loads: ``IS`` insulation is a wire property, not a load.
            # So does the first LD of a new run of LD cards (momwire#1812).
            if card.i(0) == -1 or opens_a_run:
                loads.clear()
            if card.i(0) != -1:
                loads.append(card)
        elif card.mnemonic == "MP":
            multiprocessing = Multiprocessing.from_card(card)
        elif card.mnemonic == "PT":
            print_control = PrintControl.from_card(card)
        elif card.mnemonic == "PQ":
            charge_control = ChargePrintControl.from_card(card)
        elif card.mnemonic == "EX":
            # NEC RETAINS the excitation across an execute card: a re-run
            # with no new EX re-drives the previous set (dipole_ek_rearm's
            # second AIP repeats tag 1 seg 5), while the first EX after an
            # execution replaces it (every multi-group fixture). So the list
            # is cleared lazily here, not at the execute card.
            if sources_stale:
                sources.clear()
                sources_stale = False
            # EX 0 at zero volts drives at 1 V, as the dialect's own read
            # does (momwire#2412); any other EX type is the dialect's to
            # refuse, and arrives here as the card wrote it.
            volts = ex0_volts(card) if card.i(0) == 0 else complex(card.f(4), card.f(5))
            sources.append((card.i(1), card.i(2), volts))
        elif card.mnemonic in _EXECUTE_CARDS:
            # The dialect decided which execute cards run; this walk only has
            # to stay in step with it, one entry per execute card in order.
            armed = (
                model.groups[len(groups)] if len(groups) < len(model.groups) else None
            )
            if armed is None:
                groups.append(None)
                continue
            groups.append(
                ExecuteGroup(
                    tuple(sources),
                    armed.frequencies,
                    refilled=armed.refilled,
                    report=None if card.mnemonic == "XQ" else card,
                    mp=multiprocessing,
                    pt=print_control,
                    pq=charge_control,
                    ek=armed.extended_kernel,
                    refilled_partial=armed.refilled_partial,
                    environment=armed.environment,
                    loads=tuple(loads),
                )
            )
            sources_stale = True

    return PortalDeck(
        comments=tuple(comments),
        geometry=tuple(geometry),
        data_cards=tuple(data_cards),
        groups=tuple(groups),
        loads=tuple(loads),
        ground=Ground.from_model(model.ground),
        second_medium=SecondMedium.from_model(model.second_medium),
        ground_plane_flag=model.ground_plane_flag,
        ground_plane_interpolates=model.ground_plane_interpolates,
        quiet=model.quiet,
        reduced_field=model.reduced_field,
        model=model,
        structure=structure,
    )


# --------------------------------------------------------------------------
# row formatting — the column layout IS the contract
# --------------------------------------------------------------------------


def fmt_data_card(number: int, card: Card) -> str:
    """The ``DATA CARD No:`` echo. The ``NX`` form of this line is SimNEC's
    end-of-run sentinel (grammar doc §2): ``partsMatch(parts, "DATA", "CARD",
    "No:", "", "NX")``. Two spaces, the literal, the ordinal, the mnemonic,
    four integer fields, six ``%13.5E`` reals.

    The first integer field is ``" %3d"`` and the other three ``" %5d"``, which
    below 1000 is indistinguishable from a plain ``%4d`` / ``%6d`` and above it
    is not: the ``EX 6`` gyrator idiom parks its phantom wire on tag 9901, and
    a ``%4d`` prints ``NT9901`` where the oracle prints ``NT 9901`` — the
    mnemonic and the tag run together and SimNEC's tokeniser reads one word
    where there are two. Nothing in the corpus addressed a four-digit tag on a
    card's FIRST field until ``dipole_ex6_gyrator`` (momwire#456 phase C), so
    the two spellings had been the same bytes for the whole corpus's life.
    """
    ints = "".join(
        f" {card.i(k):3d}" if k == 0 else f"{card.i(k):6d}" for k in range(4)
    )
    reals = "".join(f"{card.f(4 + k):13.5E}" for k in range(6))
    return f"  DATA CARD No:{number:4d} {card.mnemonic}{ints}{reals}"


def fmt_wire_row(n: int, p1, p2, radius, n_seg, first, last, tag) -> str:
    return (
        f" {n:5d} {p1[0]:11.5f} {p1[1]:10.5f} {p1[2]:10.5f}"
        f" {p2[0]:10.5f} {p2[1]:10.5f} {p2[2]:10.5f}"
        f" {radius:10.5f} {n_seg:5d} {first:5d} {last:5d} {tag:4d}"
    )


def fmt_segmentation_row(
    n, centre, length, alpha, beta, radius, i_minus, i_plus, tag
) -> str:
    return (
        f" {n:5d} {centre[0]:9.4f} {centre[1]:9.4f} {centre[2]:9.4f}"
        f" {length:9.4f} {alpha:9.4f} {beta:9.4f} {radius:9.4f}"
        f" {i_minus:5d} {n:5d} {i_plus:5d} {tag:5d}"
    )


def fmt_aip_row(tag, seg, voltage, current, impedance, admittance, power) -> str:
    """The 11-token row SimNEC's ``WAITINGFORSENSORS`` state reads. Fields 4
    and 5 — the CURRENT real and imaginary parts — are the only two numbers it
    keeps, and they become one entry of its Y matrix."""
    return (
        f" {tag:4d} {seg:5d}"
        f" {voltage.real:11.4E} {voltage.imag:11.4E}"
        f" {current.real:11.4E} {current.imag:11.4E}"
        f" {impedance.real:11.4E} {impedance.imag:11.4E}"
        f" {admittance.real:11.4E} {admittance.imag:11.4E}"
        f" {power:11.4E}"
    )


def fmt_network_row(tag_a, seg_a, tag_b, seg_b, values, kind) -> str:
    """One ``NETWORK DATA`` row — the SAME layout for a ``TL`` and an ``NT``.

    The two tables print different QUANTITIES under different column headers
    but the identical field widths, and they end with the same 8-wide right
    justified word: ``STRAIGHT`` / ``CROSSED`` for a line, and empty for an
    admittance matrix — which is why an ``NT`` row carries nine trailing
    spaces the fixtures preserve. Writing it as one function rather than two
    is the honest reading of that: a divergence between the two would be a
    change in the oracle, not a change in one of them.

    ``seg_a``/``seg_b`` are GLOBAL segment numbers even though the card
    addressed them relative to a tag — ``TL 1 5 2 5`` prints as ``1 5 2 14``.
    """
    (v1, v2, v3, v4, v5, v6) = values
    return (
        f" {tag_a:4d} {seg_a:5d} {tag_b:4d} {seg_b:5d}"
        f"  {v1:11.4E} {v2:11.4E}"
        f"  {v3:11.4E} {v4:11.4E}"
        f"  {v5:11.4E} {v6:11.4E} {kind:>8s}"
    )


def fmt_current_row(seg, tag, centre, length, current) -> str:
    """A 10-token CURRENTS AND LOCATION row. The ``%6d%5d`` seg/tag widths are
    load-bearing: past ~99999 segments the two run together and SimNEC's
    ``repairRunTogether`` splits ``parts[0]`` at ``len-6`` to recover them."""
    mag = abs(current)
    phase = math.degrees(math.atan2(current.imag, current.real)) if mag else 0.0
    return (
        f" {seg:5d} {tag:4d}"
        f" {centre[0]:9.4f} {centre[1]:9.4f} {centre[2]:9.4f} {length:9.5f}"
        f" {current.real:11.4E} {current.imag:11.4E} {mag:11.4E} {phase:8.3f}"
    )


# `fmt_current_row`'s layout as one %-format (momwire#1943): the same
# conversions, widths and precisions, so `%` and the f-string format each
# value through the same float and int formatting and print the same bytes
# (`tests/test_current_rows_1943.py` holds the two equal).
_CURRENT_ROW = " %5d %4d %9.4f %9.4f %9.4f %9.5f %11.4E %11.4E %11.4E %8.3f"


def fmt_current_rows(numbers, tags, centres, lengths, values) -> list[str]:
    """:func:`fmt_current_row` over a whole table at once, line for line.

    The magnitude and phase are the scalar row's: ``abs`` of each complex
    (libm's ``hypot``) and ``degrees(atan2)``, mapped through the scalar
    functions themselves (`_libm`, `_phase_deg_grid`, momwire#1448's
    byte-identity rule), and a zero magnitude prints a 0 phase. Everything
    else is the value itself, as Python ints and floats."""
    values = np.asarray(values, dtype=np.complex128).reshape(-1)
    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
    mag = _libm(abs, values)
    # The scalar row's `if mag else 0.0`: a NaN magnitude is truthy there and
    # is `!= 0` here.
    phase = np.where(mag != 0.0, _phase_deg_grid(values), 0.0)
    return [
        _CURRENT_ROW % row
        for row in zip(
            np.asarray(numbers).tolist(),
            np.asarray(tags).tolist(),
            centres[:, 0].tolist(),
            centres[:, 1].tolist(),
            centres[:, 2].tolist(),
            np.asarray(lengths, dtype=np.float64).tolist(),
            values.real.tolist(),
            values.imag.tolist(),
            mag.tolist(),
            phase.tolist(),
        )
    ]


def fmt_pattern_row(
    theta, phi, vertc_db, horiz_db, total_db, axial, tilt, sense, e_theta, e_phi
) -> str:
    """One RADIATION PATTERNS row.

    ``Execute.processResponse``'s ``PROCESSINGPATTERN`` state reads ``theta =
    parts[0]``, ``phi = parts[1]`` and the four E-field fields at ``ptr`` —
    ``ptr = 8`` for a 12-token row, ``7`` for an 11-token one. **The SENSE
    column is the whole difference**: it is a fixed-width field holding
    ``LINEAR`` / ``LEFT`` / ``RIGHT`` when the direction carries a field and
    six blanks when it does not, so a blank one vanishes under
    ``split("\\s+")`` and the row loses a token. Both forms address the same
    columns; an engine that always printed a word, or never did, would still
    parse — but it would stop matching the oracle line for line.

    VERTC is ``%10.2g``, not ``%.2f``: this ae6ty build prints the vertical
    gain to two SIGNIFICANT figures, which is why the floor shows as
    ``-1e+03`` while TOTAL on the same row shows ``-999.99``.
    """
    return (
        f"{theta:8.2f}{phi:10.2f}{vertc_db:10.2g}{horiz_db:9.2f}{total_db:9.2f}"
        f"{axial:12.4f}{tilt:10.2f} {sense:<6s}"
        f"{abs(e_theta):12.4E}{_phase_deg(e_theta):10.2f}"
        f"{abs(e_phi):12.4E}{_phase_deg(e_phi):10.2f}"
    )


def fmt_near_field_row(point, fx, fy, fz) -> str:
    """One NEAR ELECTRIC/MAGNETIC FIELDS row: location then magnitude/phase per
    Cartesian component. Exactly nine tokens — anything else ends the table for
    ``Execute``'s ``PROCESSINGNEARFIELD`` state."""
    return (
        f"{point[0]:10.4f}{point[1]:10.4f}{point[2]:10.4f}"
        f"{abs(fx):13.4E}{_phase_deg(fx):8.2f}"
        f"{abs(fy):13.4E}{_phase_deg(fy):8.2f}"
        f"{abs(fz):13.4E}{_phase_deg(fz):8.2f}"
    )


def _loading_cell(value: float | None) -> str:
    """A loading-table numeric cell — 12 blank columns when the leg is absent
    or zero, which is how the oracle prints an omitted R/L/C."""
    if value is None or value == 0.0:
        return " " * 12
    return f"{value:12.4E}"


# --------------------------------------------------------------------------
# fields — the same segment-dipole decomposition, near zone and far zone
# --------------------------------------------------------------------------


# _image_moments / _image_coeffs / _cliff_medium_2 / _cliff_image_moments /
# _far_moments / _element_fields / _polarisation / _gain_db all moved to
# `momwire._far_readout` with the far-zone readout (momwire#719 U1) and are
# imported above where this module still needs them. `_phase_deg` (above)
# did NOT move: it is also used by this module's own row formatters
# (`fmt_pattern_row`, `fmt_near_field_row`), so `_far_readout._polarisation`
# carries its own copy rather than reaching back across the boundary for a
# two-line trig helper.


# --------------------------------------------------------------------------
# solving
# --------------------------------------------------------------------------


def _advise_r_resolution(entry, port, v_gap, v_applied, i_source) -> bool:
    """momwire#1101: hand an H-matrix solve its served drive, so it can say
    when its own error estimate is as large as the R it served
    (`HMatrixSolver.advise_r_resolution`). One source only, where the served
    drive is its own adjoint. True when the solver asks for the dense
    fallback, which the caller then answers from."""
    advise = getattr(entry["solver"], "advise_r_resolution", None)
    current = complex(i_source[port])
    if advise is None or current == 0:
        return False
    advise(
        entry["signs"] * v_gap,
        current,
        complex(v_applied[port]) / current,
        coeffs=entry["X"],
    )
    return entry["solver"].r_dense_fallback_due


def _timed(solve):
    """``(y, coeffs, fill_ms, factor_ms)`` of ``solve()``, which returns
    ``(y, coeffs)``. FILL is the O(N^2) fill and FACTOR the O(N^3) LU, apart:
    one clock over the port solution hid which a large deck spends its time
    in."""
    started = time.perf_counter()
    factor_before = _lapack.factor_seconds()
    y, coeffs = solve()
    factor_s = _lapack.factor_seconds() - factor_before
    fill_ms = int(round((time.perf_counter() - started - factor_s) * 1000.0))
    return y, coeffs, fill_ms, int(round(factor_s * 1000.0))


def _y_and_port_coeffs(solver):
    """``(Y, X)`` from ONE momwire fill: the short-circuit port admittance
    matrix and the per-port basis-coefficient columns behind it — momwire's
    public ``compute_port_solution()`` (momwire#232, momwire 0.24.0).

    Until 0.24.0 this function was a four-branch dispatch keyed on each
    family's private port algebra: verbatim copies of the Galerkin and
    point-matched Y paths, plus an instance-level dual spy on
    ``_solve_with_kcl_ports`` / ``_solve_hmatrix`` for the spline families —
    the private-API debt momwire#232 tracked. The public API returns the same
    ``(y, coeffs)`` pair from the same one-fill-all-ports solve; the swap was
    verified bit-identical on all four branches before landing (momwire
    PR #250's sufficiency check: dY = dX = 0 exactly, and this repo's
    420-test portal battery passed unchanged against it).

    Family refusals (the point-matched junction-port span rule, Galerkin
    junction ports over finite ground) surface from momwire with the same
    exception types and messages the branches raised — pinned momwire-side
    in ``tests/test_port_solution.py``.
    """
    sol = solver.compute_port_solution()
    return sol.y, sol.coeffs


def _union_ports(deck: PortalDeck) -> list[tuple[int, int]]:
    """Every ``(tag, segment)`` the deck drives, in discovery order: the union
    of every execute group's ``EX`` segments.

    This is the dialect's own union rule (spec ``#one-geometry-one-port-set``)
    read in NEC's vocabulary, and it is the bridge between the two: entry ``i``
    here is model feed ``i``, so ``PortPlan.feed_ports[i]`` is the solver port
    the ``ANTENNA INPUT PARAMETERS`` row for ``(tag, seg)`` reads.

    Lifted out of :class:`DeckSolver` so the cross-deck cache key is built from
    the SAME walk the solver's port columns come from.
    """
    ports: list[tuple[int, int]] = []
    for group in deck.groups:
        if group is None:
            continue
        for tag, seg, _v in group.sources:
            if (tag, seg) not in ports:
                ports.append((tag, seg))
    return ports


@dataclass
class _Segment:
    """One NEC segment of the final structure, in NEC's global numbering."""

    number: int
    tag: int
    wire: int
    local: int
    centre: np.ndarray
    direction: np.ndarray  # p1 -> p2, unnormalised (one segment long)
    radius: float


def _structure_segments(wires) -> list[_Segment]:
    segments: list[_Segment] = []
    n = 0
    for wi, w in enumerate(wires):
        p1 = np.asarray(w.p1, dtype=float)
        p2 = np.asarray(w.p2, dtype=float)
        step = (p2 - p1) / w.n_seg
        for k in range(1, w.n_seg + 1):
            n += 1
            segments.append(
                _Segment(n, w.tag, wi, k, p1 + (k - 0.5) * step, step, w.radius)
            )
    return segments


def _segment_end_nodes(wires):
    """(node key → [signed segment number]) for every segment end.

    NEC's sign convention, used by both the junction table and the
    connection-data columns: negative when the node is the segment's END 1
    (its start), positive when it is END 2.
    """
    eps = 1e-9
    ends: dict[tuple, list[int]] = {}
    order: list[tuple] = []
    n = 0
    for w in wires:
        p1 = np.asarray(w.p1, dtype=float)
        p2 = np.asarray(w.p2, dtype=float)
        step = (p2 - p1) / w.n_seg
        for k in range(w.n_seg):
            n += 1
            for point, sign in ((p1 + k * step, -1), (p1 + (k + 1) * step, 1)):
                key = tuple(int(round(float(c) / eps)) for c in point)
                if key not in ends:
                    ends[key] = []
                    order.append(key)
                ends[key].append(sign * n)
    return ends, order


def _junction_rows(wires) -> list[str]:
    """The MULTIPLE WIRE JUNCTIONS table: one row per node where three or
    more segment ends meet (a plain two-segment joint is not a junction)."""
    ends, order = _segment_end_nodes(wires)
    rows = []
    for key in order:
        members = ends[key]
        if len(members) < 3:
            continue
        members = sorted(members, key=abs)
        body = f"{members[0]:11d}" + "".join(f"{m:5d}" for m in members[1:])
        rows.append(f"{len(rows) + 1:8d}{body}")
    return rows


def _connection_data(wires, interpolates: bool = False) -> list[tuple[int, int]]:
    """Per global segment, NEC's ``(I-, I+)`` connection columns.

    Inside a wire the neighbours are the adjacent segments. At a wire end the
    engine names whatever other segment touches the node, signed by which of
    that segment's ends lands there — so a chain reads ``k-1, k, k+1`` and a
    closed loop wraps.

    ``interpolates`` is ``GE``'s sign (:attr:`PortalDeck.ground_plane_interpolates`).
    Under a positive flag the GROUND is a connection too: nec2c's ``conect()``
    tests each end against ``z = 0`` BEFORE it searches for a touching
    segment, and writes the segment's OWN number in the column when it lands
    there — the ground counting as the thing on the far side of that end.
    Under ``GE -1`` or ``GE 0`` it never runs that test and a ground-touching
    end reads as free, which is why the flag has to reach this far. The
    tolerance is the geometry reader's own ``_SMIN``, which is nec2c's, so
    "lands on the plane" means the same thing in both places.
    """
    ends, _order = _segment_end_nodes(wires)
    eps = 1e-9

    def key(p):
        return tuple(int(round(float(c) / eps)) for c in p)

    out = []
    idx = 0
    for w in wires:
        p1 = np.asarray(w.p1, dtype=float)
        p2 = np.asarray(w.p2, dtype=float)
        step = (p2 - p1) / w.n_seg
        slen = float(norm3(step)) * _SMIN
        for k in range(w.n_seg):
            idx += 1
            a = p1 + k * step
            b = p1 + (k + 1) * step
            here = ends[key(a)]
            there = ends[key(b)]
            # An entry m is +seg when the node is that segment's END 2 and
            # -seg when it is END 1, which is already NEC's I- convention;
            # I+ is the same reading from the other side, hence the flip.
            i_minus = next((m for m in here if abs(m) != idx), 0)
            i_plus = -next((m for m in there if abs(m) != idx), 0)
            if interpolates:
                if abs(float(a[2])) <= slen:
                    i_minus = idx
                if abs(float(b[2])) <= slen:
                    i_plus = idx
            out.append((i_minus, i_plus))
    return out


# "the deck's own environment", as a default distinct from a free-space one.
_UNSET = object()


def _port_signs(built, model) -> np.ndarray:
    """``d_k = ±1`` per solver port: the deck's sign convention over momwire's.

    A delta-gap feed's polarity follows the direction the polyline WALK ran
    through its edge, and the walk is free to traverse a wire against the
    p1→p2 direction the ``GW`` card authored (a mid-structure feed on a chain
    assembled from both ends is the routine case — five of the reference
    corpus's decks hit it). NEC's convention is the card's, so every port is
    normalised back onto it by the diagonal congruence ``Y_deck = D·Y_walk·D``
    with the matching ``V_walk = D·V_deck`` on the applied voltages. Both are
    exactly what ``MomwireEngine._contract_y`` / ``_feed_W`` did before #846
    phase II; the difference is that this reads the sign off the built mesh
    rather than off a private engine attribute.

    ``momwire.deck``'s :class:`~momwire.deck._solver.PortPlan` does not carry
    the walk direction (``_polylines.py`` computes it and keeps it), so it is
    recovered here from the geometry: the polyline edge the port sits on
    against the model wire the plan says the port belongs to.

    ``built.ports`` is the plan in the SOLVER's port space (momwire#588), so
    the congruence this builds is square with the ``Y`` it is applied to and
    site ``k`` is feed ``k`` — both of which were true only by coincidence
    while a load-only site on a natively-loading basis was refused.
    """
    signs = np.ones(built.ports.n_ports)
    polylines = built.solver.wires_polylines
    feeds = built.solver.feeds
    for index, site in enumerate(built.ports.sites):
        polyline = np.asarray(polylines[feeds[index][0]], dtype=float)
        arclength = feeds[index][1]
        lengths = norm3(np.diff(polyline, axis=0))
        edge = int(np.searchsorted(np.cumsum(lengths), arclength, side="left"))
        edge = min(edge, len(lengths) - 1)
        walk = polyline[edge + 1] - polyline[edge]
        wire = model.wires[site.wire]
        authored = np.asarray(wire.vertices[-1], dtype=float) - np.asarray(
            wire.vertices[0], dtype=float
        )
        signs[index] = 1.0 if float(dot3(walk, authored)) >= 0.0 else -1.0
    return signs


@dataclass(frozen=True)
class GroupResult:
    """The portal's solve product for ONE execute group at ONE frequency —
    port currents, segment currents, and the power budget, all read off the
    cached factorisation :meth:`DeckSolver.solve_group` filled.

    The analog on the eznec seam is :class:`~momwire.dropin.nec5._printout.RunData`
    — where issue #719's design converges the two seams' solve products.
    ``solver`` is a deliberate temporary reach-through some consumers still
    need for a walk (:meth:`DeckSolver.current_elements`,
    :func:`_network_lines`, :func:`_pattern_lines`,
    :func:`_near_field_lines`); U3 removes the reach-through from
    :func:`_render_run_block`'s own row building only — those still take
    ``solver`` directly, and splitting them is deliberately NOT this unit.
    """

    driven: list[tuple[int, int, complex]]
    v_gap: np.ndarray
    v_applied: np.ndarray
    i_port: np.ndarray
    i_source: np.ndarray
    network_points: list[tuple[int, int, int]]
    segment_currents: np.ndarray
    # The charge table is read only when a `PQ` card prints it (or the NEC-4
    # dialect's charge rows ask), so it is computed on first read, not with
    # every solve (momwire#1943): ``charges_of`` is that computation, and
    # :attr:`segment_charges` caches its answer.
    charges_of: Callable[[], np.ndarray] = field(repr=False, compare=False)
    coeffs: np.ndarray
    solver: object
    p_in: float
    p_structure: float
    p_network: float
    p_radiated: float
    efficiency: float
    fill_ms: int
    factor_ms: int
    wavelength: float
    # The environment this group ran under, so every readout below the solve
    # reads the same half-space the fill did (#933).
    ground: Ground
    ground_z: float | None
    second_medium: SecondMedium | None

    @functools.cached_property
    def segment_charges(self) -> np.ndarray:
        """Per NEC segment (global order), the charge density."""
        return self.charges_of()


@dataclass(frozen=True)
class AipRow:
    """One ANTENNA INPUT PARAMETERS row's typed fields — exactly
    :func:`fmt_aip_row`'s arguments."""

    tag: int
    segment: int
    volts: complex
    current: complex
    impedance: complex
    admittance: complex
    power: float


@dataclass(frozen=True)
class SegRow:
    """One CURRENTS AND LOCATION (or CHARGE DENSITIES) row's typed fields —
    exactly :func:`fmt_current_row`'s arguments, which already serves both
    tables."""

    number: int
    tag: int
    centre_wl: np.ndarray
    length_wl: float
    value: complex


@dataclass(frozen=True)
class SegTable:
    """A CURRENTS AND LOCATION (or CHARGE DENSITIES) table as columns, one
    entry per printed row (momwire#1943): the whip prints 4,182 rows at
    each of 13 frequencies, and a typed record and an f-string per row cost
    more than the solve's readout. :meth:`rows` gives the same table as
    :class:`SegRow` records, and :meth:`lines` the printed rows."""

    numbers: np.ndarray
    tags: np.ndarray
    centre_wl: np.ndarray  # (n, 3)
    length_wl: np.ndarray
    values: np.ndarray  # complex

    def __len__(self) -> int:
        return int(self.numbers.shape[0])

    def rows(self) -> tuple[SegRow, ...]:
        return tuple(
            SegRow(int(n), int(t), c, float(length), complex(v))
            for n, t, c, length, v in zip(
                self.numbers, self.tags, self.centre_wl, self.length_wl, self.values
            )
        )

    def lines(self) -> list[str]:
        return fmt_current_rows(
            self.numbers, self.tags, self.centre_wl, self.length_wl, self.values
        )


@dataclass(frozen=True)
class RunRecords:
    """The compute half of one execute-group block — the portal's step toward
    the eznec seam's :class:`~momwire.dropin.nec5._printout.RunData`. Rows are built
    here so the render half touches no solver state for its own tables."""

    result: GroupResult
    aip_rows: tuple[AipRow, ...]
    current_rows: SegTable
    charge_rows: SegTable | None


class DeckSolver:
    """momwire behind one deck: one geometry, one fill per frequency.

    The construction is ``momwire.deck``'s (#846 phase II): the dialect parsed
    the deck into a :class:`~momwire.deck.model.DeckModel`, and
    :func:`~momwire.deck.build_solver` maps that model onto a solver family
    plus the :class:`~momwire.deck._solver.PortPlan` that says what its ports
    MEAN. This class is what sits between that plan and the printout — the
    NEC-facing half nothing in momwire speaks: global segment numbers, tags,
    the deck's own current sign convention, and the port algebra that stamps a
    load.

    Ports are the union of every execute group's ``EX`` segments and every
    ``LD`` segment, so a group is just a voltage vector over a port set that
    never changes. A series load is NEC's ld_card semantics exactly — an
    impedance in the segment's current path — which in port algebra is
    ``V_source = V_gap + Z·I``, i.e. ``V_gap = (E + Z·Y)⁻¹·V_source`` and
    ``I = Y·V_gap``. An unloaded, undriven port has ``z = 0`` and ``V = 0``,
    so it collapses to a plain shorted gap: present in the matrix, invisible
    to the physics. That is what lets one port set serve every group.
    """

    def __init__(self, deck: PortalDeck, basis: str | None = None):
        # ``basis`` names the formulation for THIS deck; ``None`` reads the
        # process's configured engine (`configure_engine`), which is the
        # portal's own contract.  The EZNEC NEC-4.2 slot passes its basis
        # explicitly because it shares the process with no portal state.
        self._basis_name = _active_basis_name if basis is None else basis
        self.portal_deck = deck
        self.model = deck.model
        self.structure = deck.structure
        self.ports = _union_ports(deck)
        if not self.ports:
            raise PortalError("deck has no EX card — nothing drives the structure")

        # The flat NEC wire list after every GM/GS transform and both
        # connection passes: tags, segment counts, endpoints, radii. This is
        # the structure every table in the printout is addressed against.
        self.wires = self.structure.wires
        self.segments = _structure_segments(self.wires)
        self.n_segments = len(self.segments)

        self._group = next(
            (i for i, g in enumerate(self.model.groups) if g is not None), None
        )
        # The operating point the first real run asks for. Building the seed
        # solver here rather than lazily keeps the port plan available before
        # anything is printed, exactly as the engine's translation used to be.
        armed = next((g for g in deck.groups if g is not None), None)
        seed = armed.freqs_mhz[0] if armed else 0.0
        seed_ek = bool(armed.ek) if armed else False
        seed_env = armed.environment if armed else self.model.environment
        self._smallest_radius = min(w.radius for w in self.wires)
        # (frequency, extended kernel, ground) -> one filled and factored
        # operator. The ground is in the key because GN arms (#933); the rest
        # of the environment is not, because the second medium never enters
        # the matrix (it is a far-field cliff term alone), and keying on it
        # would buy a second fill for a pattern-only change.
        self._cache: dict[tuple, dict] = {}
        # The geometry, translated ONCE (momwire#370). Every operating point
        # below replays this handle instead of re-chaining the model's wires
        # into polylines, and every solver built from it is handed the same
        # coordinate arrays rather than a fresh rounding of one walk.
        # momwire#2088 / #2111: messages name the deck's own GW tags. The
        # model's wires are the structure's pieces, in order.
        self._wire_names = [
            self.structure.wires[p.wire].tag for p in self.structure.pieces
        ]
        self._mesh = prepare_mesh(self.model, self._wire_names)

        built = self._build(seed, seed_ek, seed_env)
        # The SOLVER's plan, not the deck's: this class does port algebra on
        # `Y`, so every index it holds has to address a row of it. The two
        # differ only for a natively-loading basis with a load-only site,
        # where the deck plans a port the fill carries instead (momwire#588).
        plan = built.ports
        self.plan = plan
        self.n_ports = plan.n_ports
        # Port index in the solver's ordering, per union EX port and per
        # translated LD port — the plan's own bridge, in the model's feed and
        # load order, which is this walk's order by construction.
        self.feed_index: list[int] = list(plan.feed_ports)
        self.load_ports: list[tuple[int, object]] = [
            (port, spec) for port, spec in plan.loaded_ports()
        ]
        # Per MODEL load, its solver port and spec, and per model group the
        # loads in force there (momwire#1069): a group stamps its own, so a
        # deck that runs bare and then loaded answers each run as NEC does.
        self._model_loads: list[tuple[int | None, object]] = [
            (port, spec)
            for port, (_w, _a, spec) in zip(plan.load_ports, self.model.loads)
        ]
        self._group_loads: dict[int, tuple[int, ...]] = {
            index: (
                tuple(range(len(self.model.loads)))
                if group.loads is None
                else group.loads
            )
            for index, group in enumerate(self.model.groups)
            if group is not None
        }
        # Global NEC segment number → solver port index, for every segment
        # that carries a gap. Lets a readout prefer the Galerkin port current
        # (what Y is built from) over the interpolated midpoint current.
        self.port_by_segment: dict[int, int] = {
            self.global_segment(*self.structure.locate(tag, seg)): port
            for (tag, seg), port in zip(self.ports, self.feed_index)
        }
        # Whether any wire carries a material at all — the gate on the wire
        # loss term of the power budget (``LD 5`` conductivity, ``IS``
        # insulation). ``momwire.deck`` folds both into the model's per-wire
        # material record.
        self._lossy = any(w.material is not None for w in self.model.wires)
        # Whether this basis took the deck's ``LD`` loads INTO the fill rather
        # than leaving them for the port algebra (momwire#432's
        # ``_NATIVE_LOADING`` — razor, which the nec2 front door no longer
        # serves, momwire#821; kept because the tuple is the seam's and the
        # two facts below must still agree).  One ``--basis`` per process, and
        # the basis is in the operator key, so this is a property of the whole
        # DeckSolver rather than of one cached entry.  It decides two things
        # that must agree: whether ``_load_impedances`` stamps Z_L at all, and
        # whether the budget reads the load's watts back off the solver
        # (momwire#433).
        self._native_loading = isinstance(built.solver, _NATIVE_LOADING)
        # The solver ports the deck drives as CURRENT sources (the nec4
        # dialect's ``EX 6``, momwire#1295), through the same feed-to-port
        # bridge every other port reading uses.
        self._current_ports = frozenset(
            self.feed_index[i] for i in getattr(self.model, "current_feeds", ())
        )
        self._cache[(seed, seed_ek, seed_env.ground)] = self._entry(built)

    # -- construction ------------------------------------------------------

    def _build(self, freq_mhz: float, extended_kernel: bool, environment):
        """One constructed solver plus its port plan, at one operating point.

        ``environment`` is the GROUP's, not the deck's — ``GN`` arms, so two
        groups of one deck may sit over two different half-spaces (#933).
        ``momwire.deck.build_solver`` takes it as an override beside the
        frequency and the kernel, the same shape every other operating-point
        choice has; the portal recovered it by re-parsing the deck prefix and
        stamping the model with ``dataclasses.replace`` until momwire#370 put
        it on the model's own execute group.

        The mesh handle is the geometry, and the geometry is not an operating
        point: same wires, same feeds, same loads, same union port set at
        every frequency.
        """
        return build_solver(
            self.model,
            basis=self._basis_name,
            group=self._group,
            frequency_mhz=freq_mhz,
            extended_kernel=bool(extended_kernel),
            environment=environment,
            mesh=self._mesh,
            # momwire#2088: advisories name the deck's own GW tags.
            wire_names=self._wire_names,
        )

    def _entry(self, built) -> dict:
        """The cached ``(Y, X, solver)`` behind one constructed solver."""
        if _cache_serving or _cache_stats_path is not None:
            # Counted only when something asked to be measured: with the cache
            # off the instrument is off too, so its zeros are evidence rather
            # than an unread accumulator. Counted HERE rather than at `at()`'s
            # miss because the deck's first operating point is filled during
            # construction, and a fill is a fill wherever it is asked for.
            _cache_stats["fills"] += 1
        y_solver, coeffs, fill_ms, factor_ms = _timed(
            lambda: _y_and_port_coeffs(built.solver)
        )
        signs = _port_signs(built, self.model)
        if signs.shape[0] != y_solver.shape[0]:
            # The congruence below is `y * signs[:, None] * signs[None, :]`,
            # and numpy would BROADCAST a mis-sized `signs` rather than
            # complain — a length-1 vector against an N×N Y is a silent
            # global scale, not an error. That is the shape momwire#439 wore
            # (an IndexError only because `_port_signs` walked off a list
            # first) and what momwire#588's renumbering is for, so the
            # agreement is checked once per fill rather than trusted.
            raise PortalError(
                f"port-space mismatch: the plan says {signs.shape[0]} ports "
                f"and the solver built {y_solver.shape[0]} — momwire#588"
            )
        return {
            "solver": built.solver,
            "wavelength": built.wavelength,
            # Y in the DECK's sign convention (see ``_port_signs``): the
            # diagonal congruence D·Y·D that puts every port back on the
            # direction its NEC wire was authored in.
            "Y": y_solver * signs[:, None] * signs[None, :],
            "X": coeffs,
            "signs": signs,
            "fill_ms": fill_ms,
            "factor_ms": factor_ms,
        }

    def _refill_dense(self, entry: dict) -> None:
        """Replace ``entry``'s port solution, in place, with its solver's
        dense one (momwire#1101: the H-matrix route's R-resolution estimate
        fired and the dense matrix fits). In place, so every holder of the
        cached entry, later groups at this operating point included, answers
        from the dense solution; the clocks add, since both solves ran."""
        if _cache_serving or _cache_stats_path is not None:
            _cache_stats["fills"] += 1

        def dense():
            sol = entry["solver"].dense_port_solution()
            return sol.y, sol.coeffs

        sol_y, coeffs, fill_ms, factor_ms = _timed(dense)
        signs = entry["signs"]
        entry["Y"] = sol_y * signs[:, None] * signs[None, :]
        entry["X"] = coeffs
        entry["fill_ms"] += fill_ms
        entry["factor_ms"] += factor_ms

    def segment_columns(self):
        """``(numbers, tags, centres, lengths)`` of every NEC segment, as
        arrays in global order: the geometry the CURRENTS and CHARGE tables
        print, gathered once per structure (momwire#1943). A length is
        `norm3` of the segment's direction, the per-row spelling's own."""
        held = getattr(self, "_segment_columns", None)
        if held is None:
            segs = self.segments
            held = (
                np.array([s.number for s in segs], dtype=np.int64),
                np.array([s.tag for s in segs], dtype=np.int64),
                np.array([s.centre for s in segs], dtype=np.float64).reshape(-1, 3),
                norm3(
                    np.array([s.direction for s in segs], dtype=np.float64).reshape(
                        -1, 3
                    )
                ),
            )
            self._segment_columns = held
        return held

    def global_segment(self, wire: int, local: int) -> int:
        """NEC's absolute segment number for 1-based local segment ``local``
        of ``self.wires[wire]``."""
        return sum(w.n_seg for w in self.wires[:wire]) + local

    # -- per-frequency operator -------------------------------------------

    def at(
        self, freq_mhz: float, extended_kernel: bool = False, environment=_UNSET
    ) -> dict:
        """The cached (Y, X, solver) for a frequency — one fill, one factor.

        When this instance came out of the cross-deck cache (``_solver_for``)
        these entries came with it, so a re-probed deck answers with no fill at
        all, and the same structure at a NEW frequency pays one fill on top of
        a geometry parse and mesh it did not repeat.

        ``extended_kernel`` is the group's ``EK`` (issue #849) and is part of
        the cache key, not just of the fill: ``dipole_ek_rearm`` is one deck
        whose two execute groups ask for two different kernels at the SAME
        frequency, so keying on the frequency alone would answer the second
        from the first's operator. The key is written ``(freq, ek)`` rather
        than as two dicts so that adding a third operator axis later cannot
        forget one of them.
        """
        if environment is _UNSET:
            environment = self.model.environment
        key = (freq_mhz, bool(extended_kernel), environment.ground)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        entry = self._entry(self._build(freq_mhz, extended_kernel, environment))
        self._cache[key] = entry
        return entry

    def loaded_twice(self, group_index: int, cards: tuple[Card, ...] = ()) -> bool:
        """Do two loads in force at execute group ``group_index`` share a
        segment (momwire#1807, momwire#1814)?

        Both oracles then add the two impedances and close the loading table
        with a "LOADED TWICE - IMPEDANCES ADDED" note (nec2c and the licensed
        NEC-4.2, each in its own layout).  Two lumped loads are read off the
        model, where a stacked pair is two entries at one position and a card
        written twice is one entry in force twice.  A wire MATERIAL (``LD 5``
        conductivity, ``LD 2``/``LD 3`` per-metre RLC) is no port load, so it
        is read off ``cards``, the group's LD cards: a material and any other
        load on one segment draw the note on both oracles too (momwire#1814:
        an LD 5 or LD 2 on the wire beside an LD 0 on segment 8, or an LD 5
        and an LD 2 on one wire).
        """
        live = self._group_loads.get(group_index, ())
        at = [self.model.loads[k][:2] for k in live]
        return len(set(at)) != len(at) or material_loaded_twice(cards, self.segments)

    def _load_impedances(
        self, omega: float, group_index: int | None = None
    ) -> np.ndarray:
        """The per-port load impedance the PORT ALGEBRA still has to stamp, at
        one angular frequency, for the loads in force at execute group
        ``group_index`` (momwire#1069; ``None`` stamps every load, the
        deck-level reading this had before loads were scoped).

        The plan says which solver port each ``LD`` card landed on and hands
        over its :class:`~momwire.deck.model.LoadSpec`; stamping it is the
        consumer's job, because for every family but one the load is an
        impedance in the port's own current path rather than anything the fill
        knows about.

        The exception is a :data:`~momwire.deck._solver._NATIVE_LOADING` basis
        (momwire#432): ``build_solver`` hands those the same ``LD`` cards as a
        ``lumped_loads`` kwarg, so Z_L is already on the fill's diagonal and
        the admittance this method's caller solves against ALREADY carries it.
        Stamping again would apply one load twice — measured before momwire#433
        as a fed-and-loaded site reading ``Z_unloaded + 2·Z_L``, +50 Ω on a
        50 Ω ``LD`` — so the vector is structurally zero there and the load's
        watts come back from the solver's own ``lumped_load_power`` in
        :meth:`solve_group` instead of from this vector's ``p_load`` term.
        Returning zeros rather than skipping the stamp at each of the three
        consumer sites (the ``1 + Z·Y`` solve, the gap voltage, the network
        fold) is deliberate: one place to be right about, and every consumer
        keeps its single expression.
        """
        z = np.zeros(self.n_ports, dtype=np.complex128)
        if self._native_loading:
            return z
        live = (
            range(len(self._model_loads))
            if group_index is None
            else self._group_loads.get(group_index, ())
        )
        for idx, ld in (self._model_loads[k] for k in live):
            if ld.kind == "fixed":
                z[idx] += complex(ld.r, ld.x)
            elif ld.kind == "parallel":
                # `LoadSpec` refuses all three zero (`ld_rlc_refusal`), so
                # y == 0 below is only an exact L-C cancellation.
                y = 0.0 + 0.0j
                if ld.r:
                    y += 1.0 / ld.r
                if ld.l:
                    y += 1.0 / (1j * omega * ld.l)
                if ld.c:
                    y += 1j * omega * ld.c
                z[idx] += (1.0 / y) if y != 0 else 0.0
            else:
                z[idx] += _series_rlc_impedance(
                    ld.r or None, ld.l or None, ld.c or None, omega
                )
        return z

    def _composed(self, reducer, y, z_load, wavelength, driven):
        """``(V_applied, I_structure, I_source)`` from the network solve.

        ``Y_eff = Y·(1 + Z·Y)⁻¹`` folds the deck's ``LD`` loads into the
        admittance the reducer stamps onto, because that is where NEC has
        them: an ``LD`` goes on the impedance matrix's diagonal, before
        ``netwk`` ever reads the structure's admittance at a connection point.
        When no port is loaded the fold is the identity and ``Y`` is passed
        through UNTOUCHED rather than through a solve that would only round
        it — the overwhelmingly common case, and one where a needless inverse
        would move the last digits of every network deck's printout.

        The stamp keeps the IDEAL generator (``z_ref = 0``): NEC's ``EX`` is
        an ideal source and its port voltages ARE the excitation the currents
        are reconstructed from, so a source impedance would divide the drive.
        """
        n = self.n_ports
        if np.any(z_load):
            y_eff = _lapack.solve_stacked(
                (np.eye(n, dtype=np.complex128) + z_load[:, None] * y).T, y.T
            ).T
        else:
            y_eff = y
        # The read-back - pinned ports restored from their boundary
        # condition, the source current off the termination branch - is the
        # NEC-5 seam's too (`deck._networks.reduced_ports`, momwire#1336).
        # NEC phases its lines at 299.8/f, not at the SI wavelength the
        # antenna was solved at (momwire#2239).
        return reduced_ports(
            reducer,
            y_eff,
            nec_line_wavelength(wavelength),
            n,
            [port for port, _seg, _v in driven],
        )

    def _phased_drive(self, group_index, y, z_load, wavelength, driven):
        """``(reducer, (V_gap, V_applied, I_port, I_source), driven)`` for a
        group whose several sources include a current source (momwire#1295).

        The algebra is the NEC-5 slot's phased drive
        (``momwire.dropin.nec5._serve._multi_drive_state``) on this solver's port
        space.  The driven ports PARTITION: an ``EX 6`` sets its port's source
        current (the I-set), an ``EX 0`` its applied voltage (the V-set).  The
        map ``M`` from the driven ports' applied voltages to their source
        currents is measured a column at a time — one unit probe per driven
        port through the SAME response the final solve uses, so with a network
        the columns include it (antenna plus network is what a source
        delivers) — and then::

            M[I, I] · V_I  =  I_spec  −  M[I, V] · V_V

        is one small solve.  A last response at the full voltage vector is the
        state, which is therefore exactly the ``EX 0`` run at those volts: the
        superposition holds by construction rather than by agreement.

        Every driven port is HELD as a source in every probe, zero volts
        included, so a driven network endpoint cannot float in one probe and
        be pinned in another (:func:`momwire.deck._networks.build_network`).

        The set currents are restored afterwards rather than read back (the
        same rule the single current source and ``_composed`` follow): they
        come out equal to round-off, and round-off is what would print a
        ``-0.0000E+00`` where the card wrote a zero.  Without a network the
        structure current at the gap IS the source current, so it is restored
        too — the printed current at an ``EX 6`` segment is the card's.
        """
        n = self.n_ports
        ports = [port for port, _s, _v in driven]
        if len(set(ports)) != len(ports):
            raise PortalError(
                "two sources of one execute group drive the same segment; a "
                "phased drive needs one source per port"
            )
        held = tuple(ports)
        eye = np.eye(n, dtype=np.complex128)

        def respond(v_source):
            reducer = build_reducer(
                self.model, self.plan, group=group_index, voltages=v_source, held=held
            )
            if reducer is None:
                v_gap = _lapack.solve_stacked(eye + z_load[:, None] * y, v_source)
                i_port = y @ v_gap
                # The applied voltage is the gap's plus the drop across a load
                # on the driven segment (momwire#1813), as below.
                v_applied = v_gap + z_load * i_port
                return reducer, (v_gap, v_applied, i_port, i_port.copy())
            v_applied, i_port, i_source = self._composed(
                reducer, y, z_load, wavelength, driven
            )
            return reducer, (v_applied - z_load * i_port, v_applied, i_port, i_source)

        spec = np.array([value for _p, _s, value in driven], dtype=np.complex128)
        i_rows = [k for k, port in enumerate(ports) if port in self._current_ports]
        v_rows = [k for k, port in enumerate(ports) if port not in self._current_ports]
        m = np.zeros((len(ports), len(ports)), dtype=np.complex128)
        for column, port in enumerate(ports):
            probe = np.zeros(n, dtype=np.complex128)
            probe[port] = 1.0
            _reducer, (_g, _a, _i, i_probe) = respond(probe)
            m[:, column] = i_probe[ports]
        rhs = spec[i_rows]
        if v_rows:
            rhs = rhs - m[np.ix_(i_rows, v_rows)] @ spec[v_rows]
        volts = spec.copy()
        try:
            volts[i_rows] = _lapack.solve_stacked(m[np.ix_(i_rows, i_rows)], rhs)
        except np.linalg.LinAlgError as exc:
            segments = [driven[k][1] for k in i_rows]
            raise PortalError(
                f"the current sources on segments {segments} drive ports whose "
                f"voltage-to-current map is singular, so no set of voltages "
                f"delivers the set currents"
            ) from exc
        v_source = np.zeros(n, dtype=np.complex128)
        v_source[ports] = volts
        reducer, (v_gap, v_applied, i_port, i_source) = respond(v_source)
        for k in i_rows:
            i_source[ports[k]] = spec[k]
            if reducer is None:
                i_port[ports[k]] = spec[k]
        current_rows = set(i_rows)
        driven = [
            (port, segment, complex(v_applied[port]) if k in current_rows else value)
            for k, (port, segment, value) in enumerate(driven)
        ]
        return reducer, (v_gap, v_applied, i_port, i_source), driven

    def network_connection_points(self, group_index: int) -> list[tuple[int, int, int]]:
        """``(tag, global segment, solver port)`` per live network connection
        point, in the order the oracle prints them.

        Which is NOT card order and not port order: NEC partitions the
        connection segments into the ones that carry no source and the ones
        that do — its ``nteq`` and ``ntsc`` lists — and prints the first
        partition before the second, each in discovery order (a card's end A
        before its end B, cards in deck order, a segment named twice named
        once).  ``dipole_tl_shunt_crossed`` shows the split and the EX 6
        gyrator fixture shows it the other way round, with the DRIVEN point
        second even though its card names it first.

        The tag is the SEGMENT's, not the card's: they agree whenever the card
        addressed the segment through its tag, and a card that addressed it
        absolutely (``tag 0``) still prints the segment's own.
        """
        seen: list[tuple[int, int]] = []  # (global segment, port)
        for card, (port_a, port_b) in live_cards(self.model, self.plan, group_index):
            for (tag, seg), port in (
                (card.address_a, port_a),
                (card.address_b, port_b),
            ):
                entry = (self.global_segment(*self.structure.locate(tag, seg)), port)
                if entry not in seen:
                    seen.append(entry)
        sourced = {segment for _p, segment, _v in self._driven_of(group_index)}
        return [
            (self.segments[segment - 1].tag, segment, port)
            for segment, port in seen
            if segment not in sourced
        ] + [
            (self.segments[segment - 1].tag, segment, port)
            for segment, port in seen
            if segment in sourced
        ]

    def _driven_of(self, group_index: int) -> list[tuple[int, int, complex]]:
        group = self.portal_deck.groups[group_index]
        return self._driven(group) if group is not None else []

    def _driven(self, group: ExecuteGroup) -> list[tuple[int, int, complex]]:
        """``(solver port, global segment, volts)`` per ``EX`` of this group."""
        driven: list[tuple[int, int, complex]] = []
        for (tag, seg), port in zip(self.ports, self.feed_index):
            for s_tag, s_seg, volts in group.sources:
                if (s_tag, s_seg) == (tag, seg):
                    wire, local = self.structure.locate(tag, seg)
                    driven.append((port, self.global_segment(wire, local), volts))
        return driven

    def solve_group(
        self, group: ExecuteGroup, freq_mhz: float, group_index: int | None = None
    ) -> GroupResult:
        """One execute group at one frequency: port currents, segment
        currents, and the power budget — all from the cached factorisation,
        as a :class:`GroupResult`.

        The group's ``EK`` picks the operator (issue #849), so two groups of
        one deck under two kernels get two fills and two answers.

        ``group_index`` is the group's ordinal in the deck, and it matters only
        to a deck carrying ``TL``/``NT``: a network card is retained from where
        it is read to the end of the deck, so a group EARLIER than a card is
        answered with no network at all (spec ``#network-retention``).  It
        defaults to the deck's first armed group, which is the whole story for
        every deck that states its networks before its first execute card.

        **The composition.**  Without networks this is the port algebra it has
        always been: ``V_gap = (1 + Z·Y)⁻¹·V_source``, an ``LD`` impedance in
        the port's own current path, and the source current IS the segment
        current.  With them, the same loaded structure is handed to
        :class:`~momwire.networks.NetworkReducer` as ONE admittance —
        ``Y_eff = Y·(1 + Z·Y)⁻¹``, which is the port admittance of the loaded
        structure and therefore exactly what NEC's ``netwk`` sees after ``LD``
        has been added to the matrix diagonal.  The loads are not restamped in
        the reducer: they are already inside, in series inside the segment,
        which is where NEC composes them and where an ``LD`` and an ``NT`` on
        one segment have to meet.

        Three currents come out of that and they are three different numbers:

        * ``i_port`` — the STRUCTURE current at the gap, ``Y_eff·V``.  The
          currents table and the ``STRUCTURE EXCITATION DATA`` block print it.
        * ``i_source`` — the current the SOURCE delivers, antenna plus
          network, read off the reducer's termination branch.  The
          ``ANTENNA INPUT PARAMETERS`` row prints it, and it is the only one
          SimNEC reads.
        * the branch currents, which nothing prints.

        Without a network the first two are the same number, which is why the
        stub they replace could get away with saying so.
        """
        if group_index is None:
            group_index = self._group if self._group is not None else 0
        entry = self.at(
            freq_mhz, extended_kernel=group.ek, environment=group.environment
        )
        omega = 2.0 * math.pi * freq_mhz * 1e6
        y = entry["Y"]
        v_source = np.zeros(self.n_ports, dtype=np.complex128)
        driven = self._driven(group)
        # A current source (momwire#1295) is solved as a 1 V drive of its
        # port and the answer rescaled below so the SOURCE current comes out
        # at the set value.  Exact: the response is linear in the drive and
        # this is the group's sole source, so nothing else is driven to be
        # scaled with it.  Several sources with a current source among them
        # take `_phased_drive` below instead.
        set_current: complex | None = None
        if len(driven) == 1 and driven[0][0] in self._current_ports:
            port, segment, set_current = driven[0]
            driven = [(port, segment, 1.0 + 0.0j)]
        for port, _segment, volts in driven:
            v_source[port] = volts
        z_load = self._load_impedances(omega, group_index)
        # Several sources with a current source among them (momwire#1295): a
        # PHASED drive, where no single scale serves and the port voltages
        # have to be solved for.  Its own path, so the single-source and
        # all-voltage arithmetic below stays what it was to the bit.
        phased = len(driven) > 1 and any(
            port in self._current_ports for port, _s, _v in driven
        )
        if phased:
            reducer, (v_gap, v_applied, i_port, i_source), driven = self._phased_drive(
                group_index, y, z_load, entry["wavelength"], driven
            )
            p_network = 0.0
        else:
            reducer = build_reducer(
                self.model, self.plan, group=group_index, voltages=v_source
            )
            if reducer is None:
                system = np.eye(self.n_ports, dtype=np.complex128) + (
                    z_load[:, None] * y
                )
                v_gap = _lapack.solve_stacked(system, v_source)
                i_port = y @ v_gap
                # No network branch reaches this group, so the source current
                # IS the segment current and the network loss is identically
                # zero. This branch is the pre-network arithmetic to the bit,
                # which is what keeps every antenna-only fixture's printout
                # where it was.  The applied voltage is the gap's plus the drop
                # across an LD on the same segment, which sits in series with
                # the source: a current source (`EX 6`) reads its voltage, and
                # so its impedance, from here, and NEC-4.2 includes the load
                # in both (momwire#1813: 30 ohm on the fed segment of a dipole
                # answers 111.75 ohm under EX 6 as under EX 0).  Where no load
                # sits the sum adds an exact zero.
                v_applied = v_gap + z_load * i_port
                i_source = i_port
                p_network = 0.0
            else:
                v_applied, i_port, i_source = self._composed(
                    reducer, y, z_load, entry["wavelength"], driven
                )
                v_gap = v_applied - z_load * i_port

        if set_current is not None:
            port, segment, _unit = driven[0]
            if i_source[port] == 0:
                raise PortalError(
                    f"the current source on segment {segment} drives a port "
                    f"that takes no current at 1 V, so no voltage sets its "
                    f"current to {set_current}"
                )
            scale = set_current / i_source[port]
            v_gap, v_applied = v_gap * scale, v_applied * scale
            i_port, i_source = i_port * scale, i_source * scale
            # The set current is the boundary condition, restored exactly for
            # the reason `_composed` restores a pinned voltage.
            i_source[port] = set_current
            driven = [(port, segment, complex(v_applied[port]))]

        coeffs = entry["X"] @ (entry["signs"] * v_gap)
        if (
            not phased
            and len(driven) == 1
            and _advise_r_resolution(entry, driven[0][0], v_gap, v_applied, i_source)
        ):
            # momwire#1101: the whole group again, from the dense solution;
            # judged once, since a dense solve leaves nothing to judge.
            self._refill_dense(entry)
            return self.solve_group(group, freq_mhz, group_index)
        seg_currents = self._segment_currents(entry["solver"], coeffs)
        # omega from the operator's own wavelength, not from the deck's MHz
        # field: the two agree, and this is the one the solve ran at.
        omega = 2.0 * math.pi * C_LIGHT / float(entry["wavelength"])

        def charges_of(solver=entry["solver"], coeffs=coeffs, omega=omega):
            return self._segment_charges(solver, coeffs, omega)

        p_in = 0.5 * float(
            sum((volts * np.conj(i_source[p])).real for p, _s, volts in driven)
        )
        # A port-stamped load's watts through the one shared definition
        # (momwire#1340), the same readout razor's native loads use below.
        p_load = lumped_load_power(z_load, i_port)[0]
        p_wire = 0.0
        if self._lossy:
            p_wire = float(entry["solver"].wire_loss_power(coeffs)[0])
        # The third dissipation term, and the one only a _NATIVE_LOADING basis
        # has (momwire#433): its ``LD`` loads are INSIDE the fill, so ``p_load``
        # above is structurally zero for it and ``p_wire`` excludes them by
        # contract (``wire_loss_power`` counts metal, not components). Without
        # this the load's watts would land in ``p_rad`` by subtraction and the
        # printed EFFICIENCY would read a lossy antenna as a good one — and
        # disagree with every sibling basis on the same deck, which counts the
        # same watts in ``p_load``. Both terms read ``lumped_load_power``
        # (momwire#1340); only the current each is handed differs, a port's
        # here and a load knot's there.
        p_lumped = 0.0
        if self._native_loading and getattr(entry["solver"], "lumped_loads", ()):
            p_lumped = float(entry["solver"].lumped_load_power(coeffs)[0])
        p_structure = p_load + p_wire + p_lumped
        if reducer is None:
            p_rad = p_in - p_structure
        else:
            # The power that crosses the gaps into the structure, ½ Re(V_gap ·
            # I*) summed over every port, is radiation plus wire loss — and
            # what the source delivered but the gaps did not receive went into
            # the network. NEC keeps the same books: on
            # ``dipole_tl_shunt_crossed`` its RADIATED POWER is the sum of the
            # POWER column of the excitation block to the last printed digit,
            # and its NETWORK LOSS is the remainder. Under a native-loading
            # basis the loads are BEHIND the gaps too, so their watts come off
            # the same side as the wire's; ``p_load`` is zero there, which
            # leaves ``p_network`` reading the whole source-to-gap shortfall,
            # exactly as it should when nothing was stamped at the port.
            p_gap = 0.5 * float(np.sum(np.real(v_gap * np.conj(i_port))))
            p_rad = p_gap - p_wire - p_lumped
            p_network = p_in - p_load - p_gap
            if abs(p_network) <= _NETWORK_LOSS_FLOOR * abs(p_in):
                p_network = 0.0
        return GroupResult(
            driven=driven,
            v_gap=v_gap,
            v_applied=v_applied,
            i_port=i_port,
            i_source=i_source,
            network_points=self.network_connection_points(group_index)
            if reducer is not None
            else [],
            segment_currents=seg_currents,
            charges_of=charges_of,
            coeffs=coeffs,
            solver=entry["solver"],
            p_in=p_in,
            p_structure=p_structure,
            p_network=p_network,
            p_radiated=p_rad,
            efficiency=(100.0 * p_rad / p_in) if p_in > 0 else 0.0,
            fill_ms=entry["fill_ms"],
            factor_ms=entry["factor_ms"],
            wavelength=entry["wavelength"],
            ground=group.ground,
            ground_z=(group.environment.ground_z if group.environment.ground else None),
            second_medium=group.second_medium,
        )

    # -- field sources -----------------------------------------------------

    def current_elements(self, result: GroupResult, subdiv: int = 1):
        """``(mid, moment, nodes, delta)`` for the whole structure — momwire's
        own ``element_currents``.

        The portal carried a near-verbatim duplicate of this walk until #846
        phase II (same mesh walk, same moments, same steps); momwire ships it
        publicly, so the copy is gone and only the deck-direction re-signing
        below — which is NEC's convention, not momwire's — stays here.
        """
        return result.solver.element_currents(result.coeffs, subdiv=subdiv)

    def far_elements(self, result: GroupResult):
        """``(mid, moment, seg_mid)``: the far-field sum's sources, momwire's
        own ``far_elements`` (the solved current integrated along each
        segment, momwire#1664), and per source its segment's midpoint, which
        an RP 2 / RP 3 cliff picks its medium by."""
        return result.solver.far_elements(result.coeffs, segment_mids=True)

    def _element_match(self, solver):
        """``(nearest, dirs)`` — which momwire ELEMENT answers each NEC segment.

        Geometry only: no coefficients, so both readouts that need the map
        (`_segment_currents` and `_segment_charges`) share one walk and one
        set of tie-breaks rather than two copies that can drift apart on a
        crossed deck.

        Held per mesh, keyed by the mesh itself (every polyline's points and
        every edge's element count) rather than by the solver object: a deck
        solves one mesh at every frequency, and the dense segment-by-element
        search is O(N^2) in memory and time. The ELT whip (4,392 segments)
        ran it twice per frequency, 13.4 s of a 41 s, 13-frequency deck.
        """
        # Three readouts per frequency ask with the same solver: the key (a
        # few ms of bytes on the whip) is built once per solver, not per ask.
        last = getattr(self, "_element_match_last", None)
        if last is not None and last[0]() is solver:
            return last[1]
        # A prepared mesh hands every solver the same frozen arrays, so the
        # structure the held map was made for is recognised by who its
        # polylines ARE (`_identity_memo`: the held tuple keeps them alive, so
        # an id is never another array's) and the segment counts, not by a
        # copy of every coordinate. Any other solver takes the bytes key.
        frozen = frozen_tuple(solver.wires_polylines)
        counts = None
        result = None
        fast = getattr(self, "_element_match_fast", None)
        if frozen is not None:
            counts = tuple(map(tuple, solver.n_per_edge_per_wire))
            if (
                fast is not None
                and fast[0] == counts
                and len(fast[1]) == len(frozen)
                and all(a is b for a, b in zip(fast[1], frozen, strict=True))
            ):
                result = fast[2]
        if result is None:
            key = (
                tuple(
                    np.asarray(p, dtype=float).tobytes() for p in solver.wires_polylines
                ),
                tuple(tuple(int(n) for n in ns) for ns in solver.n_per_edge_per_wire),
            )
            held = getattr(self, "_element_match_held", None)
            if held is not None and held[0] == key:
                result = held[1]
            else:
                result = self._element_match_uncached(solver)
                self._element_match_held = (key, result)
            if frozen is not None:
                self._element_match_fast = (counts, frozen, result)
        try:
            self._element_match_last = (weakref.ref(solver), result)
        except TypeError:  # a solver that takes no weak reference
            self._element_match_last = None
        return result

    def _element_match_uncached(self, solver, rows: int | None = None):
        """`_element_match`'s search, every call (see there).

        Row-blocked (momwire#1943): the NEC segments are taken ``rows`` at a
        time against every element, so the temporaries are ``rows`` x M rather
        than the N x M x 3 difference tensor the whole-structure broadcast
        built (about 420 MB on the ELT whip's 4,182 segments, once per
        launch). Each row's arithmetic is the broadcast's own, element for
        element -- the same differences, squares and left-to-right sum, the
        same dot products and the same first-minimum ``argmin`` -- so the
        blocking moves no bit of ``nearest``. ``rows`` is the tests' knob;
        the default holds each rows x M temporary near 8 MB.
        """
        # The knot walk over every wire at once (`_mesh_walk`, bit for bit
        # the per-edge linspace walk), each element its knots' mean and chord.
        knots, offs = _mesh_walk.wire_knots(
            solver.wires_polylines, solver.n_per_edge_per_wire
        )
        lo, hi = _mesh_walk.interior_pairs(offs)
        mids = 0.5 * (knots[hi] + knots[lo])
        dirs = knots[hi] - knots[lo]

        wanted = np.array([s.centre for s in self.segments])
        wanted_dir = np.array([s.direction for s in self.segments])
        # Position alone is not enough to name an element: two wires that CROSS
        # share a segment midpoint exactly, and a plain nearest-midpoint search
        # then reads both NEC segments off whichever polyline came first —
        # dipole_rp_crossed_quadrature printed wire 1's port current on wire
        # 2's segment 14, a 90-degree error hidden behind a perfectly plausible
        # magnitude. Require the element to run along the NEC segment too, and
        # fall back to pure distance if nothing does.
        unit_e = dirs / np.maximum(norm3(dirs)[:, None], 1e-30)
        unit_s = wanted_dir / np.maximum(norm3(wanted_dir)[:, None], 1e-30)
        unit_e_t = unit_e.T
        n_seg, n_el = wanted.shape[0], mids.shape[0]
        if rows is None:
            rows = max(1, (1 << 20) // max(n_el, 1))
        # The squared distance a component at a time, ``(dx² + dy²) + dz²``:
        # numpy's sum over a length-3 axis adds left to right, so this is the
        # broadcast's own value, without its rows x M x 3 tensor and strided
        # reduce (four times faster on the whip).
        mids_t = np.ascontiguousarray(mids.T)
        nearest = np.empty(n_seg, dtype=np.intp)
        for start in range(0, n_seg, rows):
            stop = min(start + rows, n_seg)
            block = wanted[start:stop]
            d = block[:, 0:1] - mids_t[0]
            d2 = d * d
            d = block[:, 1:2] - mids_t[1]
            d2 += d * d
            d = block[:, 2:3] - mids_t[2]
            d2 += d * d
            aligned = np.abs(unit_s[start:stop] @ unit_e_t) >= 0.5
            cost = np.where(aligned, d2, np.inf)
            fallback = ~np.isfinite(cost).any(axis=1)
            cost[fallback] = d2[fallback]
            nearest[start:stop] = np.argmin(cost, axis=1)
        return nearest, dirs

    @staticmethod
    def _element_centres(solver) -> list[np.ndarray]:
        """Per SOLVED wire, the arc of each element's centre: every wire's
        `_wire_arc_at_knot` at once (`_mesh_walk`, bit for bit), each
        element's centre the mean of its two knots' arcs. The currents table
        and the charge table both read the basis there."""
        knots, offs = _mesh_walk.wire_knots(
            solver.wires_polylines, solver.n_per_edge_per_wire
        )
        arc = _mesh_walk.wire_arcs(knots, offs)
        lo, hi = _mesh_walk.interior_pairs(offs)
        mid_arc = 0.5 * (arc[lo] + arc[hi])
        e_off = offs - np.arange(offs.size, dtype=np.int64)
        e_off[0] = 0
        return [mid_arc[a:b] for a, b in zip(e_off[:-1], e_off[1:])]

    def _segment_currents(self, solver, coeffs) -> np.ndarray:
        """Per NEC segment (global order), the current at the segment's
        CENTRE, signed along the deck's own p1→p2 direction.

        The centre is where NEC reads a segment's current, and where a gap
        feed sits, so a driven segment's row is its own input current.  Until
        momwire#2240 this was the mean of the element's two end-knot currents,
        which is not the centre value: on a 21-segment dipole the feed row
        read 0.5 % from the ANTENNA INPUT PARAMETERS current, an end segment
        4 % from nec2c's, and an undriven port's row (what a multi-port Y is
        read from, momwire#2241) missed superposition by 2.3e-3.  On the
        pulse basis the two readings are one number (its arc samples are
        the knot means, interpolated).

        momwire walks the translated polylines in its own direction, so a
        segment the walker traversed backwards carries the opposite current
        sign; the dot product against the deck wire's direction puts every
        segment back on NEC's convention.
        """
        nearest, _dirs = self._element_match(solver)
        # Walked over `solver.wires_polylines`, so read in the SOLVED wire
        # numbering (a wire listed twice is solved once, momwire#1042).
        per_wire = solver.currents_at_knots(
            coeffs, self._element_centres(solver), _solved=True
        )
        vals = np.concatenate([np.asarray(v) for v in per_wire], axis=0)
        table = self._segment_signs(solver) * vals[nearest]
        # Snap a zero's round-off (see `_CURRENT_RESIDUAL_FLOOR`).
        scale = float(np.max(np.abs(table))) if table.size else 0.0
        if scale > 0.0:
            table = np.where(
                np.abs(table) < _CURRENT_RESIDUAL_FLOOR * scale, 0.0 + 0.0j, table
            )
        return table

    def _segment_signs(self, solver) -> np.ndarray:
        """Per NEC segment, +1.0 where its matched element runs along the
        deck's p1→p2 direction and -1.0 where it runs against it: geometry
        alone, so held with `_element_match`'s map (the same key)."""
        nearest, dirs = self._element_match(solver)
        held = getattr(self, "_segment_signs_held", None)
        if held is not None and held[0] is nearest:
            return held[1]
        authored = np.array([seg.direction for seg in self.segments], dtype=np.float64)
        signs = np.where(dot3(dirs[nearest], authored) >= 0, 1.0, -1.0)
        self._segment_signs_held = (nearest, signs)
        return signs

    def _segment_charges(self, solver, coeffs, omega: float) -> np.ndarray:
        """Per NEC segment, the linear charge density at its centre, C/m
        (momwire#652).

        ``q = −(1/jω)·dI/ds``, read off the basis through `current_slopes`
        rather than differenced around it — momwire#497's argument, and the
        same quantity the NEC-5 seam prints.

        **No re-signing, and that is not an oversight.** `_segment_currents`
        has to flip an element the walker traversed backwards, because the
        current is a vector component and NEC names its direction. The charge
        density is a SCALAR and the traversal cancels inside it: on a backwards
        element momwire reports both ``I → −I`` and ``s → −s``, so ``dI/ds`` —
        and therefore ``q`` — is the number it already was. Measured on a deck
        that forces the case (two wires written TOWARD a shared apex, so
        chaining must reverse one): every segment's charge matches the oracle
        in sign, tag 1 negative-real and tag 2 positive-real, with magnitudes
        inside the cross-basis gap the currents table already carries.

        That is a statement about the WALKER, not about the deck. Writing a
        wire backwards in the deck reverses the ``EX`` drive it carries, which
        negates the whole solution — the oracle negates identically, and
        `test_pq_a_reversed_deck_negates_the_charge_the_way_the_oracle_does`
        pins the pair rather than asserting an invariance that is not there.
        """
        nearest, _dirs = self._element_match(solver)
        slopes = solver.current_slopes(
            coeffs, self._element_centres(solver), _solved=True
        )  # solved wires, as walked (momwire#1042)
        flat = np.concatenate([np.asarray(s) for s in slopes], axis=0)
        charges = -flat / (1j * omega)
        table = charges[np.asarray(nearest[: len(self.segments)])]
        # Snap the symmetry residual at the source (see `_CHARGE_RESIDUAL_FLOOR`):
        # a charge under the floor is exactly 0+0j, which prints as
        # `0.0000E+00` with phase `0.000` in every process.
        scale = float(np.max(np.abs(table))) if table.size else 0.0
        if scale > 0.0:
            table = np.where(
                np.abs(table) < _CHARGE_RESIDUAL_FLOOR * scale, 0.0 + 0.0j, table
            )
        return table


# --------------------------------------------------------------------------
# the cross-deck solver cache
# --------------------------------------------------------------------------
#
# The protocol is stateless per deck — every deck re-sends its whole geometry
# and a sweep arrives as N independent decks — but nothing in it forbids the
# ENGINE remembering. ``DeckSolver`` already caches (geometry, frequency) →
# factors WITHIN a deck; this keeps the whole ``DeckSolver`` across decks, so a
# re-probed structure reuses the parse, the mesh, the port maps, the network
# rows AND the per-frequency fills, and the same structure at a new frequency
# pays only the new fill (issue #823).
#
# What a hit must guarantee is that the cached instance is the operator the
# arriving deck asks for. That makes the key the whole contract: it is built
# from the parsed deck rather than its text (so comments, whitespace and card
# formatting cannot split it) and it carries EVERYTHING that moves a number in
# the operator — see ``_operator_key``.
#
# Serving is opt-in (``--cache``) and off by default; ``--cache-stats PATH``
# measures the hit rate a live session would see without serving anything.
# ``_solver_for`` is where the three modes part company.

# A few hundred MB is inside the machine budget for a crew of four engines, and
# the cache degrades to exactly the pre-#823 behaviour when it is full (every
# arrival misses and re-solves). It is a SAFETY NET rather than a working
# limit: momwire drops the factored operator after its solve, so what an entry
# retains is X (n_basis × n_ports per cached frequency) and the solver's own
# geometry — the whole bench corpus MEASURES at 44 to 111 kB an entry, which is
# thousands of structures before the cap binds. It bites where it should, on
# array-scale meshes. Deliberately a constant and not a knob: a per-process
# daemon with a tunable memory cap is a support surface nobody asked for.
_CACHE_BYTES_CAP = 384 * 1024 * 1024

# operator key → the solver built for it, least-recently-used first.
_solver_cache: OrderedDict[tuple, DeckSolver] = OrderedDict()

# operator key → its last measured size in bytes. Kept alongside rather than
# recomputed per sweep because sizing an entry costs a graph walk (~1 ms) and
# only ONE entry can have grown since the last arrival: the one the previous
# deck rendered through. Re-walking the whole cache per deck would put the
# eviction pass in front of the physics it exists to save.
_cache_sizes: dict[tuple, int] = {}

# The instrument. Tests read these instead of parsing timing text — the point
# of the cache is that the printout is IDENTICAL either way, so the printout
# cannot be the evidence. Nothing here is ever printed to SimNEC.
_cache_stats = {"hits": 0, "misses": 0, "evictions": 0, "fills": 0, "bytes": 0}

# Serving is OFF unless the portal-dialog command line asks for it (``--cache``).
# The cache is an optimisation for a workload nobody has measured yet: a live
# SimNEC session's real re-probe rate is an empirical question, and until it is
# answered the default has to be the behaviour that has been shipped and
# validated. `--cache-stats PATH` answers it at zero risk — see `_solver_for`.
_cache_serving = False
_cache_stats_path: str | None = None

# The keys seen this invocation in DRY-RUN mode. A key-set, never solvers: the
# point of the dry run is to measure the hit rate without retaining a single
# byte of physics, so there is no memory growth and no way for a stale answer
# to be served by a mode that is only supposed to be counting.
_dry_run_keys: set[tuple] = set()

# Decks framed this invocation — the DENOMINATOR of the hit rate, and not a
# cache statistic: a refused deck moves nothing in `_cache_stats` but is still
# a deck the session sent.
_decks_rendered = 0


def _cache_mode() -> str:
    """``serving`` / ``dry-run`` / ``off`` — what the command line asked for."""
    if _cache_serving:
        return "serving"
    return "dry-run" if _cache_stats_path is not None else "off"


def _reset_solver_cache() -> None:
    """Empty the cache and zero the instrument. Called by ``main`` for the same
    reason it re-reads ``--basis``: engine state is per invocation, never
    sticky, and a fresh process must be indistinguishable from a fresh call."""
    global _decks_rendered
    _solver_cache.clear()
    _cache_sizes.clear()
    _dry_run_keys.clear()
    _decks_rendered = 0
    for key in _cache_stats:
        _cache_stats[key] = 0


def _write_cache_stats() -> None:
    """The measurement file, rewritten after EVERY deck.

    After every deck because SimNEC ends a session with ``Process.destroy()``
    — a kill, not an EOF — so an exit-time write is a write that never happens.
    The file is tiny (one flat object), so the cost is a few hundred bytes of
    I/O against seconds of physics, and it goes out through a temp file and a
    rename so a reader never catches a half-written object.

    Read it as: ``hits`` is the answer to "would a cache have helped" —
    decks whose operator had already been solved in this session. In dry-run
    mode ``fills`` is what the stock engine actually paid, so ``hits`` against
    ``decks_rendered`` is the saving on offer; ``entries`` and ``bytes`` are
    zero there because nothing is retained.

    Failures are swallowed on purpose. This engine may write NOTHING to stdout
    (it would corrupt the transcript) and nothing to stderr (NEC2Daemon never
    drains it, so a full pipe buffer deadlocks the UI — grammar doc §10.9), so
    an unwritable path can only be allowed to cost the measurement, never the
    session.
    """
    if _cache_stats_path is None:
        return
    payload = {
        "mode": _cache_mode(),
        "decks_rendered": _decks_rendered,
        "hits": _cache_stats["hits"],
        "misses": _cache_stats["misses"],
        "fills": _cache_stats["fills"],
        "evictions": _cache_stats["evictions"],
        "bytes": _cache_stats["bytes"],
        "entries": len(_solver_cache),
    }
    tmp = f"{_cache_stats_path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
            handle.write("\n")
        os.replace(tmp, _cache_stats_path)
    except OSError:
        pass


# `--save-decks DIR` (momwire#1080): where every deck this engine receives is
# written as a standalone `.nec`, or None (the default) for nowhere.  Per
# invocation like the cache flags, reset by `configure_engine`.
_save_decks_dir: str | None = None
_decks_saved = 0


def _save_deck(body: str) -> None:
    """Write one received deck to :data:`_save_decks_dir`, if one was asked for.

    The reason it exists: a SimNEC circuit whose antenna is written in
    SimNEC's portal language (``NECWire(...)``, ``dcl`` variables) carries no
    cards in its ``.ssn`` — SimNEC evaluates the script and sends the deck to
    the engine — so the deck this engine receives is the only place that
    model exists as cards.  Saved, it loads anywhere a ``.nec`` does.

    The body is written as received, every card and comment in order (the
    ``CM`` version card included), with ``EN`` in place of the frame's
    terminator: SimNEC frames decks with ``NX``, which in a FILE means "a
    second structure follows", and a saved deck is one structure.  The line
    ending follows the body's own.

    Named ``<local time>-<sequence>.nec``: the sequence is per process and
    keeps two decks sent within one second apart, and nothing in the deck
    names its circuit reliably enough to name the file by.

    Failures are swallowed, for the reason :func:`_write_cache_stats` gives:
    this engine may write nothing to stdout or stderr, so a full disk can cost
    the saved copy and never the session.  The directory itself was checked
    when the flag was read.
    """
    global _decks_saved
    if _save_decks_dir is None:
        return
    _decks_saved += 1
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(_save_decks_dir, f"{stamp}-{_decks_saved:04d}.nec")
    newline = "\r\n" if body.endswith("\r") else "\n"
    try:
        with open(path, "x", encoding="utf-8", newline="") as handle:
            handle.write(body.rstrip("\r\n") + newline + "EN" + newline)
    except OSError:
        pass


def _operator_key(deck: PortalDeck) -> tuple:
    """The identity of the linear operator this deck describes.

    Read off the parsed :class:`~momwire.deck.model.DeckModel` rather than off
    the cards, because the model IS the operator's statement: the wires the
    fill runs over (vertices, radii, per-edge element counts and each wire's
    material — a ``LD 5`` conductivity or an ``IS`` jacket lands in the fill),
    the ground, the port set in order, and the loads whose gaps the fill has
    to cut. Two decks that differ only in spelling produce the same model and
    therefore the same key.

    Everything that changes the matrix, the drive columns, or their ordering:

    * the wires — geometry after every ``GM``/``GS`` transform, both
      connection passes and the junction shatter;
    * the ground — kind and constants, and its ABSENCE (free space is a
      distinct value, not a missing one), plus the plane's height;
    * the loads — position and :class:`~momwire.deck.model.LoadSpec`, which is
      the set ``_load_impedances`` stamps and the set that cuts gaps;
    * the port set, in order — the model's own feed union;
    * the kernel flag, per execute group — see below;
    * the basis: solver class, solver kwargs and banner suffix. One process has
      one ``--basis``, so this can never differ between two live decks; it is in
      the key anyway because a self-contained key cannot be read wrong.

    Deliberately NOT in the key, because none of them move the operator:

    * ``FR`` — frequency is the key of ``DeckSolver.at``, one level down. Two
      decks alike but for their ``FR`` SHARE this entry and that is the point.
    * ``EX`` VOLTAGES — X's columns are per-1 V and the voltage applies at
      readout (``solve_group``). Only an EX's PLACEMENT is in the key, via the
      port set.
    * ``RP``/``NE``/``NH``/``PT``/``XQ``/``MP`` — readout and print
      control, computed from the result after the solve.
    * ``CM``/``CE`` comments, and card formatting — the key is built from the
      parsed deck, so a re-sent deck that differs only in whitespace hits.
    * ``GD`` — the second medium reaches NEC's far field only through ``RP``'s
      cliff modes and moves nothing in the operator (grammar doc §12.6). It is
      excluded so a GD knob-drag HITS, which is safe because a hit rebinds
      ``portal_deck`` to the arriving deck (``_solver_for``): no cached
      instance ever carries a stale ``GD``, whatever a later far-field path
      chooses to read. ``test_a_gd_card_change_hits_and_still_answers_fresh``
      is the proof, and it compares against a FRESH PROCESS rather than
      against itself, so it stays a proof if ``GD`` ever grows a far field.

    ``EK`` used to be the conservative entry — kept on the argument that a
    card whose whole meaning is "compute the operator differently" must never
    be answered from an entry built without it, even while momwire had no
    other kernel to build with. Since issue #849 it is an ordinary one: the
    flag IS the operator now (``DeckSolver.at`` fills per kernel), and a wrong
    hit here would serve a reduced-kernel answer to a deck that asked for the
    extended one. The tuple stays per GROUP, because that is the granularity
    the card has.
    """
    cls, kwargs, suffix = _active_basis
    model = deck.model
    return (
        model.wires,
        # The ground: kind, constants, the plane's height — and the GE flag,
        # which specifies no ground at all (the physics is GN's alone) and is
        # kept in the key for the same reason it was before the rewire: a deck
        # whose wire touches the plane would move both, and a self-contained
        # key cannot be read wrong. The PER-GROUP grounds ride alongside it,
        # because GN arms (#933) and a cached instance carries one filled
        # operator per (frequency, kernel, ground).
        (model.ground, model.ground_z, model.ground_plane_flag),
        # The per-group GROUND alone, not the whole ``Environment``: the
        # second medium travels in there too, and it is the one thing this
        # key deliberately excludes (see the ``GD`` paragraph above).
        tuple(g.environment.ground for g in deck.groups if g is not None),
        model.loads,
        # Which of them each group stamps (momwire#1069): a hit answers out of
        # the CACHED model, so two decks alike but for where an `LD` sits
        # relative to an execute card must not share an entry.
        tuple(g.loads for g in model.groups if g is not None),
        tuple((wire, arclength) for wire, arclength, _volts in model.feeds),
        # The network cards, WHOLE — endpoints, payload and `first_group`.
        # Their endpoints cut gaps, so they move the port set and therefore
        # the matrix; their payloads and scoping do not, but a cache hit
        # rebinds only ``portal_deck`` and answers out of the CACHED
        # instance's model, so a deck differing from a resident one in a
        # single admittance would otherwise be served the resident one's
        # network. Silent and wrong, for a key entry that costs nothing.
        model.networks,
        tuple(g.ek for g in deck.groups if g is not None),
        (cls.__name__, tuple(sorted(kwargs.items())), suffix),
        # The deck's own pragma features (`_features.pragma_scope`): the
        # solver reads them at construction, as its variables, so a deck
        # asking for one must not be answered by an entry built without it,
        # nor the other way round.
        tuple(sorted(_features.pragmas_on())),
    )


def _resident_bytes(root: object, limit: int = 50_000) -> int:
    """A cache entry's honest size: every distinct object reachable from it,
    numpy arrays at their ``nbytes`` and everything else at ``getsizeof``.

    Walked rather than computed because the entry's cost is not one formula:
    ``X`` is ``n_basis × n_ports`` complex128 per cached frequency, ``Y`` is
    small, and whatever the momwire solver retains after its solve (geometry,
    basis polynomials, any factor it holds) is momwire's business and changes
    between releases. The per-object term is in there because it MEASURES as
    the bigger half — a mid-size fixture's entry is ~30 kB of array against
    ~900 Python objects — so an arrays-only estimate would let the cache hold
    several times the memory the cap names.

    Distinct objects only (id-keyed), and the object count is bounded: this is
    accounting, not a measurement, and it runs once per cached deck.
    """
    seen: set[int] = set()
    total = 0
    stack: list[object] = [root]
    while stack and len(seen) < limit:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            total += obj.nbytes
            continue
        total += sys.getsizeof(obj)
        if isinstance(obj, dict):
            stack += list(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack += list(obj)
        elif hasattr(obj, "__dict__"):
            stack += list(vars(obj).values())
    return total


def _cache_measure(key: tuple) -> None:
    """(Re)size one entry. An entry GROWS after it is stored — every new
    frequency adds an ``at()`` fill to the instance the cache is holding — so
    the size taken at insertion drifts low exactly on the sweep the cache
    exists to serve, and the entry that just rendered is re-walked."""
    solver = _solver_cache.get(key)
    if solver is not None:
        _cache_sizes[key] = _resident_bytes(solver)


def _cache_evict() -> None:
    """Drop least-recently-used entries until the estimate is under the cap.

    The most recent entry is never evicted: one structure too big for the cap
    should still answer its own second execute group from its own factors,
    which is what a cache that "degrades to today's behaviour" means — a full
    cache costs a re-solve per arrival and nothing else.
    """
    total = sum(_cache_sizes.values())
    while total > _CACHE_BYTES_CAP and len(_solver_cache) > 1:
        key, _solver = _solver_cache.popitem(last=False)
        total -= _cache_sizes.pop(key, 0)
        _cache_stats["evictions"] += 1
    _cache_stats["bytes"] = total


def _solver_for(deck: PortalDeck) -> DeckSolver:
    """The :class:`DeckSolver` for this deck, in whichever of the three modes
    the command line asked for.

    **off** (the default). A fresh solver, and nothing else happens: no key is
    computed, no counter moves, no reference is kept. This branch is the
    pre-#823 code path to the byte, which is the point — the cache is opt-in
    until a live session says it earns its keep, and "opt-in" has to mean the
    default costs nothing rather than costs a little.

    **dry-run** (``--cache-stats PATH`` alone). The key IS computed and
    counted against the keys already seen, so the stats file answers "how many
    of this session's decks would a cache have served" — but the solver is
    built fresh every time and never retained. Nothing can be served from a
    mode that is only measuring, and the process grows no memory for it. This
    is the zero-risk live experiment.

    **serving** (``--cache``). The cached instance when its operator has been
    seen, a fresh one otherwise.

    A hit rebinds ``portal_deck`` to the ARRIVING deck. Everything the cached
    instance derived from the old one is in the key and therefore identical,
    but the attribute is a live reference the printout reads through
    (``_pattern_lines``, ``_near_field_lines``), and the arriving deck is the
    honest answer to "which deck is being rendered" for anything read from it
    later — the ``GD`` exclusion above rests on exactly this, and #842's cliff
    modes made it load-bearing.

    The cap is enforced in the serving branch, at deck arrival: the entry the
    PREVIOUS deck rendered through is re-sized (its fills are done now), the
    arriving deck's entry is sized or created, and the oldest go. So the deck
    about to be rendered is always resident, and the overshoot is one deck's
    worth of new frequencies.
    """
    if not _cache_serving:
        if _cache_stats_path is None:
            return DeckSolver(deck)
        key = _operator_key(deck)
        # Construction first here too, so a refused deck moves no statistic in
        # dry-run either — the counts stay comparable with serving mode's.
        solver = DeckSolver(deck)
        if key in _dry_run_keys:
            _cache_stats["hits"] += 1
        else:
            _cache_stats["misses"] += 1
            _dry_run_keys.add(key)
        return solver

    if _solver_cache:
        _cache_measure(next(reversed(_solver_cache)))
    key = _operator_key(deck)
    cached = _solver_cache.get(key)
    if cached is not None:
        _cache_stats["hits"] += 1
        _solver_cache.move_to_end(key)
        cached.portal_deck = deck
        _cache_evict()
        return cached
    # Construction first, and the counter after it: a deck this engine refuses
    # raises here and moves NOTHING — no entry, no statistic — so a refusal is
    # neither served from the cache nor recorded in it.
    solver = DeckSolver(deck)
    _cache_stats["misses"] += 1
    _solver_cache[key] = solver
    _cache_measure(key)
    _cache_evict()
    return solver


# --------------------------------------------------------------------------
# the printout
# --------------------------------------------------------------------------


def _arc_or_helix_rows(card: Card, wire_no: int, seg_total: int) -> list[str]:
    """A ``GA`` or ``GH`` card's lines in the STRUCTURE SPECIFICATION, as
    nec2c's ``datagn`` (cases 8 and 10) and ``helix`` print them
    (momwire#1651, ``tests/fixtures/nec2_ga_gh_1651``).

    ``GA``: one row, the arc radius and its two angles where a ``GW`` prints
    its ends.  ``GH``: the spacing, length and wire radius with the segment
    columns, the four helix radii as written (trailing blank included), and
    one line of nec2c's own arithmetic -- the cone angle of a tapered helix
    (printed in RADIANS, as nec2c does) or the pitch angle and the wire length
    per turn of a constant-radius one.  The elliptical form's diameter is
    nec2c's expression as written, ``sqrt((M*M + m*m)/2*M)``."""
    n_seg, tag = card.i(1), card.i(0)
    first, last = seg_total + 1, seg_total + n_seg
    if card.mnemonic == "GA":
        return [
            f" {wire_no:5d} ARC RADIUS: {card.f(2):9.5f}  FROM: {card.f(3):8.3f}"
            f" TO: {card.f(4):8.3f} DEGREES       {card.f(5):11.5f}"
            f" {n_seg:5d} {first:5d} {last:5d} {tag:4d}"
        ]
    s, hl, a1, b1, a2, b2, rad = (card.f(k) for k in range(2, 9))
    rows = [
        f" {wire_no:5d} HELIX STRUCTURE - SPACING OF TURNS: {s:8.3f} AXIAL"
        f" LENGTH: {hl:8.3f}  {rad:8.3f} {n_seg:5d} {first:5d} {last:5d} {tag:4d}",
        f"       RADIUS X1:{a1:8.3f} Y1:{b1:8.3f} X2:{a2:8.3f} Y2:{b2:8.3f} ",
    ]
    if a2 != a1:
        cone = math.atan(a2 / (abs(hl) + (abs(hl) * a1) / (a2 - a1)))
        rows.append(f"       THE CONE ANGLE OF THE SPIRAL IS {cone:10.4f}")
        return rows
    if b1 == 0.0:
        # `helix` defaults B1 to A1 inside its segment loop, before this.
        b1 = a1
    if a1 == b1:
        hdia = 2.0 * a1
        pitch = math.atan(s / (math.pi * hdia))
        turn = hdia * math.pi / math.cos(pitch)
        pitch = 180.0 * pitch / math.pi
    else:
        hmaj, hmin = (2.0 * a1, 2.0 * b1) if a1 >= b1 else (2.0 * b1, 2.0 * a1)
        hdia = math.sqrt((hmaj * hmaj + hmin * hmin) / 2 * hmaj)
        turn = 2.0 * math.pi * hdia
        pitch = (180.0 / math.pi) * math.atan(s / (math.pi * hdia))
    rows.append(
        f"       THE PITCH ANGLE IS: {pitch:.4f}    THE LENGTH OF WIRE/TURN IS:"
        f" {turn:.4f}"
    )
    return rows


def _structure_rows(deck: PortalDeck, solver: DeckSolver) -> list[str]:
    """The STRUCTURE SPECIFICATION body: the geometry cards as the deck wrote
    them, with the transform annotations the oracle interleaves."""
    rows: list[str] = []
    wire_no = 0
    # Running REAL segment count: GX/GR multiply the structure, and the
    # oracle numbers a GW written after one from the post-replication total
    # (`dipole_gx_reflected_pair`: the trailing GW is segments 19-27, not
    # 10-18). GM's replicating form also grows the structure, but only by the
    # ITS-selected block — no committed fixture pins that numbering yet, so
    # it keeps the card-count behavior for now.
    seg_total = 0
    for card in deck.geometry:
        if card.mnemonic == "GW":
            wire_no += 1
            n_seg = card.i(1)
            rows.append(
                fmt_wire_row(
                    wire_no,
                    (card.f(2), card.f(3), card.f(4)),
                    (card.f(5), card.f(6), card.f(7)),
                    card.f(8),
                    n_seg,
                    seg_total + 1,
                    seg_total + n_seg,
                    card.i(0),
                )
            )
            seg_total += n_seg
        elif card.mnemonic in ("GA", "GH"):
            wire_no += 1
            rows += _arc_or_helix_rows(card, wire_no, seg_total)
            seg_total += card.i(1)
        elif card.mnemonic == "GX":
            # nec2c geometry.c case 1: flags normalized to 0/1, printed X Y Z
            # with '*' for an unselected plane, then reflc doubles N per
            # firing plane.
            code = card.i(1)
            ix = int((code // 100) % 10 != 0)
            iy = int((code // 10) % 10 != 0)
            iz = int(code % 10 != 0)
            rows.append(
                "      STRUCTURE REFLECTED ALONG THE AXES "
                f"{'*X'[ix]} {'*Y'[iy]} {'*Z'[iz]}"
                f" - TAGS INCREMENTED BY {card.i(0)}"
            )
            seg_total *= 2 ** (ix + iy + iz)
        elif card.mnemonic == "GR":
            # nec2c geometry.c case 2; reflc's rotation branch multiplies N
            # by the structure count.
            nop = card.i(1)
            rows.append(
                f"  STRUCTURE ROTATED ABOUT Z-AXIS {nop} TIMES"
                f" - LABELS INCREMENTED BY {card.i(0)}"
            )
            seg_total *= max(nop, 1)
        elif card.mnemonic == "GS":
            rows.append(f"     STRUCTURE SCALED BY FACTOR: {card.f(2):10.5f}")
        elif card.mnemonic == "GM":
            rows.append("     THE STRUCTURE HAS BEEN MOVED, MOVE DATA CARD IS:")
            rows.append(
                f" {card.i(0):5d} {card.i(1):5d}"
                + "".join(f" {card.f(2 + k):10.5f}" for k in range(7))
            )
    if deck.ground_plane_flag:
        rows.append("")
        rows.append("     GROUND PLANE SPECIFIED.")
        if deck.ground_plane_interpolates:
            # nec2c geometry.c ``conect()``: the second line is the POSITIVE
            # flag's alone, and it is unconditional on the geometry — a
            # ``GE 1`` deck standing clear of the plane prints it too
            # (measured on the oracle, 2026-08-20).  It is the one line here
            # the oracle terminates itself, which is where the extra blank
            # before TOTAL SEGMENTS comes from.
            rows.append(
                "     WHERE WIRE ENDS TOUCH GROUND, CURRENT WILL BE "
                "INTERPOLATED TO IMAGE IN GROUND PLANE."
            )
            rows.append("")
    total = solver.n_segments
    rows.append("")
    rows.append(
        f"     TOTAL SEGMENTS USED: {total}   "
        f"SEGMENTS IN A SYMMETRIC CELL: {total}   SYMMETRY FLAG: 0"
    )
    return rows


def _segmentation_rows(deck: PortalDeck, solver: DeckSolver) -> list[str]:
    rows = []
    connections = _connection_data(solver.wires, deck.ground_plane_interpolates)
    for seg, (i_minus, i_plus) in zip(solver.segments, connections):
        d = seg.direction
        length = float(norm3(d))
        alpha = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        beta = math.degrees(math.atan2(d[1], d[0]))
        rows.append(
            fmt_segmentation_row(
                seg.number,
                seg.centre,
                length,
                alpha,
                beta,
                seg.radius,
                i_minus,
                i_plus,
                seg.tag,
            )
        )
    return rows


# The types whose LD card is a wire MATERIAL rather than a port load.
_MATERIAL_LD_TYPES = frozenset({2, 3, 5})


def ld_card_segments(card: Card, segments) -> frozenset[int]:
    """The global segment numbers an ``LD`` card names: a nonzero tag counts
    that tag's segments (FROM 0 is all of them), tag 0 counts globally (FROM
    and THRU 0 is every segment), and a THRU of 0 is FROM alone
    (momwire#1814: ``LD 0 1 8 0`` loads segment 8, on nec2c and NEC-4.2)."""
    tag, first = card.i(1), card.i(2)
    last = card.i(3) or first
    hits = []
    count = 0
    for seg in segments:
        if tag:
            if seg.tag != tag:
                continue
            count += 1
            if first and not first <= count <= last:
                continue
        elif first and not first <= seg.number <= last:
            continue
        hits.append(seg.number)
    return frozenset(hits)


def material_loaded_twice(cards: tuple[Card, ...], segments) -> bool:
    """Does a wire material share a segment with another load in force
    (:meth:`DeckSolver.loaded_twice`)?  A zero-valued card loads nothing."""
    named = [
        (card.i(0) in _MATERIAL_LD_TYPES, ld_card_segments(card, segments))
        for card in cards
        if card.i(0) != -1 and any(card.f(k) for k in range(4, 7))
    ]
    return any(
        (mine or theirs) and hits & others
        for i, (mine, hits) in enumerate(named)
        for theirs, others in named[i + 1 :]
    )


def loading_address(card: Card, *, all_cell: str, tag_width: int) -> str:
    """A loading row's ``ITAG FROM THRU`` columns as both oracles print them
    (momwire#1661, momwire#1814): tag 0 blank, FROM and THRU blank when both
    are 0 (the whole wire), ``all_cell`` for tag, FROM and THRU all 0 (every
    segment), and a THRU of 0 printed as FROM.  ``tag_width`` is the dialect's
    ITAG column; FROM and THRU are four wide after one space each."""
    tag, first, last = card.i(1), card.i(2), card.i(3)
    if tag == 0 and first == 0 and last == 0:
        return all_cell
    head = " " * tag_width if tag == 0 else f"{tag:{tag_width}d}"
    if first == 0 and last == 0:
        return head + " " * 10
    return f"{head} {first:4d} {last or first:4d}"


def _loading_rows(cards: tuple[Card, ...]) -> list[str]:
    """The LOADING table's rows for the ``LD`` cards in force at one execute
    card (:attr:`ExecuteGroup.loads`, momwire#1069)."""
    rows = []
    for card in cards:
        kind = card.i(0)
        cells = [None] * 6
        if kind in (0, 1, 2, 3):
            cells[0], cells[1], cells[2] = card.f(4), card.f(5), card.f(6)
            name = "PARALLEL" if kind in (1, 3) else "SERIES"
            if kind in (2, 3):
                name += " (PER METER)"
        elif kind == 4:
            cells[3], cells[4] = card.f(4), card.f(5)
            name = "FIXED IMPEDANCE"
        elif kind == 5:
            cells[5] = card.f(4)
            name = "WIRE"
        else:
            raise PortalError(f"LD type {kind} is not supported by this engine")
        rows.append(
            " "
            + loading_address(card, all_cell=" ALL" + " " * 10, tag_width=5)
            + "".join(_loading_cell(v) for v in cells)
            + _LOADING_TYPE_TAIL[name]
        )
    return rows


def _environment_lines(ground: Ground, freq_mhz: float) -> list[str]:
    pad = " " * 28
    if ground.kind == "free":
        return [_ENVIRONMENT_HEADER, f"{pad}FREE SPACE"]
    if ground.kind == "pec":
        return [_ENVIRONMENT_HEADER, f"{pad}PERFECT GROUND"]
    omega = 2.0 * math.pi * freq_mhz * 1e6
    eps_c = complex(ground.eps_r, -ground.sigma / (omega * EPS0))
    label = (
        "FINITE GROUND - REFLECTION COEFFICIENT APPROXIMATION"
        if ground.kind == "refl"
        else "FINITE GROUND - SOMMERFELD SOLUTION"
    )
    lines = [_ENVIRONMENT_HEADER]
    if ground.kind == "sommerfeld":
        # Column 0, between the header and the label: Execute reads parts[3]
        # into necRun.timings (grammar doc §4.8). We build no ground tables,
        # so the figure is honestly zero.
        lines.append("Somnec Computation Time 0")
    lines += [
        f"{pad}{label}",
        f"{pad}RELATIVE DIELECTRIC CONST:{ground.eps_r:7.3f}",
        f"{pad}CONDUCTIVITY:{ground.sigma:11.3E} MHOS/METER",
        f"{pad}COMPLEX DIELECTRIC CONSTANT:{eps_c.real:12.4E}{eps_c.imag:11.4E}j",
    ]
    return lines


@dataclass(frozen=True)
class PatternGrid:
    """One ``RP`` card's far field over its grid, before any layout: the
    compute half of :func:`_pattern_lines`, shared with the NEC-2D printout
    (momwire#2138) so both layouts print one solve's numbers.

    ``e_theta``/``e_phi`` are the PRINTED fields (at the card's range when it
    has one), ``g_v``/``g_h`` the linear power gains, both ``(n_theta,
    n_phi)``; ``floor_scale`` converts a printed field to the amplitude
    ``FFLD`` returns, the basis NEC's field floor is written in."""

    mode: int
    second: SecondMedium | None
    rng: float
    at_range: bool
    prop: complex
    thetas: np.ndarray
    phis: np.ndarray
    e_theta: np.ndarray
    e_phi: np.ndarray
    g_v: np.ndarray
    g_h: np.ndarray
    floor_scale: float


def pattern_grid(
    card: Card, solver: DeckSolver, result: GroupResult, freq_mhz: float
) -> PatternGrid:
    """:class:`PatternGrid` for one ``RP 0`` / ``RP 2`` / ``RP 3`` card."""
    mode = card.i(0)
    n_theta, n_phi = max(card.i(1), 1), max(card.i(2), 1)
    theta0, phi0, d_theta, d_phi = card.f(4), card.f(5), card.f(6), card.f(7)
    rng = card.f(8)
    at_range = rng >= _FIELD_FLOOR2

    thetas = theta0 + d_theta * np.arange(n_theta)
    phis = phi0 + d_phi * np.arange(n_phi)
    wavelength = result.wavelength
    k = 2.0 * math.pi / wavelength
    second = result.second_medium
    mid, moment, seg_mid = solver.far_elements(result)
    # E = -j·ηk/(4π)·e^(-jkr)/r·M_perp, through the one pattern path both
    # seams print (`_far_readout.pattern_fields`, momwire#1336).
    prop = np.exp(-1j * k * rng) / rng if at_range else complex(1.0)
    e_theta, e_phi, g_v, g_h = pattern_fields(
        mid,
        moment,
        k,
        thetas,
        phis,
        result.ground,
        result.ground_z,
        freq_mhz * 1e6,
        result.p_in,
        cliff=(mode, second) if mode in _CLIFF_KIND and second is not None else None,
        prop=prop,
        cliff_mid=seg_mid,
    )
    # The printed field over the amplitude FFLD returns, which is the basis
    # NEC's blank-SENSE threshold is written in.
    floor_scale = 1.0 / (wavelength * abs(prop))
    return PatternGrid(
        mode,
        second,
        rng,
        at_range,
        prop,
        thetas,
        phis,
        e_theta,
        e_phi,
        g_v,
        g_h,
        floor_scale,
    )


def _pattern_lines(
    card: Card, solver: DeckSolver, result: GroupResult, freq_mhz: float
) -> list[str]:
    """The RADIATION PATTERNS table for one ``RP 0`` / ``RP 2`` / ``RP 3``.

    Two of the card's fields change the table's SHAPE rather than its values,
    and both are issue #802's:

    * ``I1 > 1`` (a cliff mode) prepends the FAR FIELD GROUND PARAMETERS
      block. It is printed whenever the mode asks for one, even in free space
      where it can move nothing;
    * ``F5 = RFLD = 0`` is the gain-only form. The two-line RANGE /
      EXP(-JKR)/R header is not printed at all, and the E columns carry the
      far-field amplitude itself instead of the field at a range — the same
      numbers scaled by ``RFLD/lambda``. The GAIN columns never depended on
      the range and do not move.

    A deck with wires BELOW the interface prints this table like any other
    (momwire#570). ``_far_moments`` serves those elements through the
    transmitted far-zone factors rather than through an image, so nothing
    here has to know which side of the plane the current is on.

    **Where the soil's absorption shows.** Not in the POWER BUDGET: this
    portal follows NEC's own books, where radiated power is the input minus
    the structure's own loss, so a buried deck's EFFICIENCY is still about
    its conductors. The energy the ground takes shows up in the pattern
    itself — every buried element's contribution carries the transmitted
    wave's decaying depth leg — and, integrated, in the AVERAGE POWER GAIN
    line below, which for a buried deck comes out well under 1.
    """
    field = pattern_grid(card, solver, result, freq_mhz)
    mode, second, rng, at_range, prop = (
        field.mode,
        field.second,
        field.rng,
        field.at_range,
        field.prop,
    )
    thetas, phis, e_theta, e_phi = field.thetas, field.phis, field.e_theta, field.e_phi
    g_v, g_h, floor_scale = field.g_v, field.g_h, field.floor_scale
    n_theta, n_phi = len(thetas), len(phis)
    d_theta, d_phi = card.f(6), card.f(7)

    out = []
    if mode in _CLIFF_KIND:
        out += _far_field_ground_lines(mode, second)
    out += [_PATTERN_HEADER]
    if at_range:
        out += [
            "",
            f"                             RANGE:{rng:14.6E} METERS",
            f"                             EXP(-JKR)/R:{1.0 / rng:13.5E} AT PHASE:"
            f"{math.degrees(math.atan2(prop.imag, prop.real)):8.2f} DEGREES",
        ]
    out += ["", *_PATTERN_TABLE_HEADER]
    raw2 = floor_scale * floor_scale
    # XNDA's A digit (momwire#1079, measured on the oracle: 0, 1, 2, 5, 11,
    # 101, 1002...): 0 prints no average, any other digit prints the AVERAGE
    # POWER GAIN line, and 2 prints that line INSTEAD of the rows.  Only over
    # a two-dimensional grid, though: a single theta or phi cut prints its
    # rows and neither the line nor the two blanks above it, whatever the
    # digit (oracle 1.17, 2026-12-19, invented dipole decks: 3x1, 1x3, 2x1
    # and 1x1 grids under A = 1 and A = 2 print rows alone; 3x2 and 2x2
    # average). momwire#1611 found it: momwire#1465's two-RP deck asks for a
    # single cut.
    plane = n_theta > 1 and n_phi > 1
    averaged = plane and card.i(3) % 10 != 0
    rows_printed = not (averaged and card.i(3) % 10 == 2)
    for j in range(n_phi if rows_printed else 0):
        for i in range(n_theta):
            et, ep = complex(e_theta[i, j]), complex(e_phi[i, j])
            # A component under NEC's own field floor is the fill's rounding
            # dust (a linear dipole's cross-pol lands ~16 orders under the
            # co-pol), and printing it would print the MAGNITUDE AND ANGLE OF
            # ZERO — digits that move with process history (heap layout
            # steers vectorized-math lane splits at the ULP level) and
            # reddened the served==stock exactness gates under xdist load
            # (momwire#403). Zero it before anything derived from it prints.
            if (et.real * et.real + et.imag * et.imag) * raw2 <= _FIELD_FLOOR2:
                et = 0j
            if (ep.real * ep.real + ep.imag * ep.imag) * raw2 <= _FIELD_FLOOR2:
                ep = 0j
            axial, tilt, sense = _polarisation(et, ep, floor_scale)
            out.append(
                fmt_pattern_row(
                    thetas[i],
                    phis[j],
                    _gain_db(float(g_v[i, j])),
                    _gain_db(float(g_h[i, j])),
                    _gain_db(float(g_v[i, j] + g_h[i, j])),
                    axial,
                    tilt,
                    sense,
                    et,
                    ep,
                )
            )
    if plane:
        out += ["", ""]
    if averaged:
        out.append(_average_gain_line(g_v + g_h, thetas, d_theta, d_phi, n_phi))
    out.append(_PATTERN_TIME)
    return out


def _far_field_ground_lines(mode: int, second: SecondMedium | None) -> list[str]:
    """The FAR FIELD GROUND PARAMETERS block, plus the two blanks under it.

    ``RDPAT`` prints this for any mode above 1 (``IF (IFAR.LT.2) GO TO 2``),
    whether or not there is a
    ground for it to describe and whether or not the deck ever sent a card to
    fill it in — a cliff mode with no ``GD`` and no second medium on the ``GN``
    prints the block with four zeros in it, which is what a missing ``second``
    renders here.
    """
    pad = " " * 31
    fields = second or SecondMedium()
    return [
        _FAR_FIELD_GROUND_HEADER,
        "",
        "",
        f"{pad}--- {_CLIFF_KIND[mode]} CLIFF ---",
        f"{pad}EDGE DISTANCE= {fields.edge_distance:9.2f} METERS",
        f"{pad}       HEIGHT= {fields.height:9.2f} METERS",
        f"{pad}--- SECOND MEDIUM ---",
        f"{pad}RELATIVE DIELECTRIC CONST= {fields.eps_r2:10.3f}",
        f"{pad}      GROUND CONDUCTIVITY= {fields.sigma2:10.3f} MHOS",
        "",
        "",
    ]


def _average_gain_line(gain, thetas, d_theta, d_phi, n_phi) -> str:
    """``AVERAGE POWER GAIN`` over the sampled solid angle.

    The quadrature is :func:`~momwire._far_readout.average_gain`'s, which
    recovered it from two nec2c fixtures and which the NEC-5 seam shares; a
    full sphere prints a round ``(+4.0000)*PI`` and a hemisphere
    ``(+2.0000)*PI``.
    """
    average, solid = average_gain(gain, thetas, d_theta, d_phi, n_phi)
    return (
        f"  AVERAGE POWER GAIN:{average:12.4E} - SOLID ANGLE USED IN AVERAGING: "
        f"({solid / math.pi:+7.4f})*PI STERADIANS"
    )


def _near_field_lines(card: Card, solver: DeckSolver, result: GroupResult) -> list[str]:
    """The NEAR ELECTRIC / MAGNETIC FIELDS table for one ``NE``/``NH`` grid.

    The arithmetic is every seam's (:mod:`momwire._near_readout`,
    momwire#1336): the element sum, plus the PEC image over a perfect ground,
    plus ``C₂·image + remainder`` over the Sommerfeld one (``GN 2``,
    momwire#550) — the same composition the NEC-5 seam answers its finite
    grounds with, read off the same solve.  ``GN 0``'s reflection-coefficient
    solve has no near-field spelling with a measurement behind it and
    refuses by name, as does the one cell over a finite ground no
    composition answers, a point on a wire's ground contact.  A deck with a
    buried wire and a point in the soil read the NEC-5 seam's buried
    composition (momwire#1653, here since momwire#1659).
    """
    magnetic = card.mnemonic == "NH"
    points, field = near_field_values(card, solver, result)

    header = _NEAR_H_HEADER if magnetic else _NEAR_E_HEADER
    table = _NEAR_H_TABLE_HEADER if magnetic else _NEAR_E_TABLE_HEADER
    out = [header, "", *table] if magnetic else [header, *table]
    for point, (fx, fy, fz) in zip(points, field, strict=True):
        out.append(fmt_near_field_row(point, fx, fy, fz))
    out.append(_NEAR_FIELD_TIME)
    return out


def near_field_values(
    card: Card, solver: DeckSolver, result: GroupResult
) -> tuple[np.ndarray, list[tuple[complex, complex, complex]]]:
    """``(points, [(Fx, Fy, Fz)])``: one ``NE``/``NH`` grid's field, the
    compute half of :func:`_near_field_lines` (shared with the NEC-2D
    printout, momwire#2138), each component already through the printed
    dust floor described there."""
    magnetic = card.mnemonic == "NH"
    # NEC varies X fastest, then Y, then Z (dipole_ne_nearfield.out).
    points = rectangular_grid(
        tuple(max(card.i(k), 1) for k in (1, 2, 3)),
        (card.f(4), card.f(5), card.f(6)),
        (card.f(7), card.f(8), card.f(9)),
    )
    ground = near_ground(result.solver)
    if ground.kind == "refl-coef":
        raise PortalError(REFUSE_NEAR_FIELD_REFL_COEF.format(card=card.mnemonic))
    if ground.kind == "compose":
        _refuse_finite_ground_near_field(card, solver, points, ground.ground_z)
    k = 2.0 * math.pi / result.wavelength
    elements = solver.current_elements(result, subdiv=_NEAR_FIELD_SUBDIV)
    # The walk's per-wire edge counts and its resampling are what assign each
    # knot in the plane its side in the buried composition (momwire#1659).
    field = near_field_at(
        points,
        elements,
        k,
        solver._smallest_radius,
        magnetic,
        ground,
        result.solver.omega,
        counts=element_counts(result.solver),
        subdiv=_NEAR_FIELD_SUBDIV,
    )

    values = []
    for value in field:
        fx, fy, fz = complex(value[0]), complex(value[1]), complex(value[2])
        # Same departure as _pattern_lines (momwire#403), extended to this
        # table (momwire#464): a symmetry-killed component is fill round-off,
        # not signal, and printing it prints the MAGNITUDE AND ANGLE OF ZERO
        # -- digits that move with process history and reddened the
        # served==stock byte oracle under load. Unlike the RP path, there is
        # no FFLD-basis rescale to undo first: _element_fields already
        # returns the printed unit (volts/metre for NE, amps/metre for NH)
        # at the point, so the floor applies directly to it. |value| <=
        # 1e-10 is six orders under the observed dust (EX = 9.1237E-17
        # against a 2.6506E-01 EZ at the same point, dipole_ne_nearfield) and
        # nowhere near a legitimate weak reading: a 1 W dipole's far field
        # only falls to 1e-10 V/m past ~1e11 m, and the differential lane
        # never compares this table's E/H columns against the oracle
        # (test_portal_differential.py has no E-column; test_portal.py's
        # cross-engine check floors a dead component at 1e-4 of the row's
        # live one, five orders above this bar).
        if fx.real * fx.real + fx.imag * fx.imag <= _PRINTED_DUST_FLOOR2:
            fx = 0j
        if fy.real * fy.real + fy.imag * fy.imag <= _PRINTED_DUST_FLOOR2:
            fy = 0j
        if fz.real * fz.real + fz.imag * fz.imag <= _PRINTED_DUST_FLOOR2:
            fz = 0j
        values.append((fx, fy, fz))
    return points, values


def _refuse_finite_ground_near_field(card: Card, solver: DeckSolver, points, ground_z):
    """Raise for the one near-field cell no Sommerfeld composition answers.

    A deck with a buried wire and a point in the soil are answered, by the
    buried composition (:mod:`momwire._near_buried`, momwire#1653; this door
    and the NEC-4.2 slot since momwire#1659).  What is left is a point ON a
    wire end standing on the finite ground, asked through the NEC-5 seam's
    geometry (:func:`~momwire._near_readout.near_point_refusal`): the image
    cancels the contact charge only by ``2/(1+ε̃)``, so the field there
    diverges as the current is resampled.  The sentence is this door's own.
    """
    polylines = [np.array([w.p1, w.p2], dtype=float) for w in solver.wires]
    verdict = near_point_refusal(points, polylines, ground_z, below=False)
    if verdict is None:
        return
    _kind, point, wire = verdict
    where = f"({point[0]:g}, {point[1]:g}, {point[2]:g}) metres"
    raise PortalError(
        f"{card.mnemonic} asks for the field at {where}, which is where wire "
        f"{solver.wires[wire].tag} stands on the finite ground, and the field AT "
        f"a wire's ground contact over a finite ground is singular (the image "
        f"cancels the contact charge only by 2/(1+epsilon)), so no sampling of "
        f"it converges. Every point off the contact is served"
    )


def _wire_arc_at_knot(solver, w_idx: int) -> np.ndarray:
    """Cumulative arc length at every knot of one meshed wire, metres.

    Built from the same knot walk `_element_match` uses, so the arc positions
    handed to `current_slopes` name the same elements the segment map matched
    (momwire#652). A polyline wire accumulates across its edges, which is why
    this is a cumulative sum rather than an even division of the whole.
    """
    polyline = solver.wires_polylines[w_idx]
    parts = []
    for i, n_e in enumerate(solver.n_per_edge_per_wire[w_idx]):
        seg = np.linspace(polyline[i], polyline[i + 1], n_e + 1)
        parts.append(seg if i == 0 else seg[1:])
    knots = np.vstack(parts)
    step = norm3(np.diff(knots, axis=0))
    return np.concatenate([[0.0], np.cumsum(step)])


def _charge_segments(
    pq: ChargePrintControl | None, solver: DeckSolver
) -> list[_Segment]:
    """The ``CHARGE DENSITIES`` rows a ``PQ`` card leaves standing.

    Deliberately not `_printed_segments`: the range is addressed the same way,
    but WHICH cards restrict is not the same question — ``PQ`` restricts on any
    printing flag, ``PT`` only on flag 0 (and does something else entirely on
    the others, momwire#655). Sharing the walk would have meant sharing that,
    and the two were measured separately for exactly this reason.
    """
    if pq is None or not pq.restricted:
        return solver.segments
    first = solver.global_segment(*solver.structure.locate(pq.tag, pq.first))
    last = solver.global_segment(*solver.structure.locate(pq.tag, pq.last))
    return [s for s in solver.segments if first <= s.number <= last]


def _printed_segments(pt: PrintControl | None, solver: DeckSolver) -> list[_Segment]:
    """The CURRENTS AND LOCATION rows a ``PT`` card leaves standing.

    Only the ``PT 0 <tag> <first> <last>`` form restricts anything, and its
    range is addressed the way an ``EX`` card addresses a segment: relative to
    the tag, with ``tag = 0`` meaning absolute segment numbers. A zero
    ``first`` prints everything (measured), so it is ``first`` that switches
    the restriction on -- and a zero ``last`` then means "just ``first``"
    rather than "to the end" (``PT 0 1 2 0`` prints segment 2 alone).
    :attr:`PrintControl.row_range` owns that default.

    The suppressing forms never reach here: the render half reads
    :attr:`PrintControl.suppressed` and emits no section at all.
    """
    if pt is None or not pt.restricted:
        return solver.segments
    lo, hi = pt.row_range
    first = solver.global_segment(*solver.structure.locate(pt.tag, lo))
    last = solver.global_segment(*solver.structure.locate(pt.tag, hi))
    return [s for s in solver.segments if first <= s.number <= last]


def _network_lines(
    solver: DeckSolver, result: GroupResult, group_index: int
) -> list[str]:
    """The two network blocks, or nothing at all for an antenna-only group.

    ``NETWORK DATA`` first — one banner, then the rows grouped by KIND with
    the table header re-emitted when the kind changes.  That grouping is the
    oracle's, and it is not card order: a deck that reads ``TL``, ``NT``,
    ``TL`` prints both lines under one header and then the admittance matrix
    (probe ``p3``), while a deck that reads ``NT`` first prints the matrix
    first.  Within a kind the cards keep their deck order, and a ``STRAIGHT``
    line followed by a ``CROSSED`` one is ONE table, not two.

    Then ``STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS``, which is
    the same eleven-column row as ``ANTENNA INPUT PARAMETERS`` reading the
    STRUCTURE current rather than the source's — at a driven connection point
    the two rows print the same segment and different currents, and the
    difference is what the network carried.
    """
    points = result.network_points
    if not points:
        return []
    live = live_cards(solver.model, solver.plan, group_index)
    out = [_NETWORK_DATA_HEADER]
    for kind in _kind_order(card.kind for card, _pair in live):
        out += _NETWORK_TL_TABLE_HEADER if kind == "TL" else _NETWORK_NT_TABLE_HEADER
        for card, _pair in live:
            if card.kind != kind:
                continue
            out.append(_network_row(solver, card))
    out += ["", "", _NETWORK_EXCITATION_HEADER, *_NETWORK_EXCITATION_TABLE_HEADER]
    out += [fmt_aip_row(*row) for row in network_excitation_rows(result)]
    return [*out, "", ""]


def network_excitation_rows(result: GroupResult) -> list[tuple]:
    """The ``STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS`` rows,
    each :func:`fmt_aip_row`'s seven arguments (shared with the NEC-2D
    printout, momwire#2138)."""
    points = result.network_points
    rows = []
    v_applied = result.v_applied
    i_port = result.i_port
    for tag, segment, port in points:
        volts = complex(v_applied[port])
        current = complex(i_port[port])
        # The momwire#403 dust floor, on its third print path (#477 was the
        # second).  An OPEN connection point — an all-zero NT, or any card
        # whose circuit leaves the gap undriven — has an analytically-zero
        # current, and printing the raw residual prints the magnitude and
        # angle of zero: ~1e-19 A whose sign and digits move with process
        # history, plus an impedance and power that are noise over noise
        # (~1e16 Ω).  CI's byte oracle caught exactly that on
        # ``dipole_nt_all_zero`` the first run after the #476 dump tap was
        # armed.  Under the floor the current IS zero, and the derived
        # columns follow it through the existing guards: Z's ``current != 0``
        # branch, Y = 0/V, P = 0.  nec2c prints its own dust here (the
        # committed capture reads 1.5e-17 A, 4.3e16 Ω) — a documented
        # departure, same as the near-field table's.  The floor applies to
        # the printed unit (amps); the weakest legitimate connection current
        # in the corpus is ~1e-7 A (the ex6 gyrator's phantom row), three
        # orders above it.
        if (
            current.real * current.real + current.imag * current.imag
            <= _PRINTED_DUST_FLOOR2
        ):
            current = 0j
        rows.append(
            (
                tag,
                segment,
                volts,
                current,
                volts / current if current != 0 else complex(0.0, 0.0),
                current / volts if volts != 0 else complex(0.0, 0.0),
                0.5 * (volts * np.conj(current)).real,
            )
        )
    return rows


def _kind_order(kinds) -> list[str]:
    """The distinct row kinds in first-appearance order."""
    seen: list[str] = []
    for kind in kinds:
        if kind not in seen:
            seen.append(kind)
    return seen


def _network_row(solver: DeckSolver, card) -> str:
    """One ``NETWORK DATA`` row for one card.

    The ``TL`` row prints the RESOLVED length, so a zero-length card's
    automatic straight-line distance between the two segment centres shows up
    here before it shows up in any impedance — which is the cheapest possible
    gate on that rule and the reason ``dipole_tl_zero_length`` is a fixture.
    """
    ends, values, kind = network_row_values(solver, card)
    return fmt_network_row(*ends, values, kind)


def network_row_values(solver: DeckSolver, card) -> tuple[list[int], tuple, str]:
    """``([tag, seg, tag, seg], six reals, kind)`` for one ``NETWORK DATA``
    row: :func:`_network_row`'s numbers, shared with the NEC-2D printout
    (momwire#2138). ``kind`` is ``""`` for an ``NT`` card, ``STRAIGHT`` or
    ``CROSSED`` for a ``TL`` one, whose length is the resolved one."""
    ends = []
    for tag, seg in (card.address_a, card.address_b):
        segment = solver.global_segment(*solver.structure.locate(tag, seg))
        ends += [solver.segments[segment - 1].tag, segment]
    f1, f2, f3, f4, f5, f6 = card.payload
    if card.kind == "NT":
        return ends, (f1, f2, f3, f4, f5, f6), ""
    branches = card_branches(card, 0, 1, solver.model.wires)
    line = branches[0]
    return (
        ends,
        (line.z0, line.length, f3, f4, f5, f6),
        "CROSSED" if line.transposed else "STRAIGHT",
    )


def _advise_point_gaps(solver, result, aip_rows, freq_mhz: float) -> None:
    """momwire#2496: `_point_gap`'s advisory for each driven segment, a gap
    of zero width at its centre, read on its own printed V/I. Reads only,
    once per deck: the memory is the solver's, for the deck it is serving
    now (a ``--cache`` hit rebinds a cached solver to the arriving deck)."""
    ground = result.ground
    if ground.kind == "pec":
        medium = "pec"
    elif ground.kind in ("refl", "sommerfeld"):
        omega = 2.0 * math.pi * freq_mhz * 1e6
        medium = complex(ground.eps_r, -ground.sigma / (omega * _point_gap.EPS0))
    else:
        medium = None
    gaps = []
    for row in aip_rows:
        seg = solver.segments[row.segment - 1]
        length = float(np.linalg.norm(seg.direction))
        height = (
            None
            if medium is None or result.ground_z is None
            else float(seg.centre[2]) - float(result.ground_z)
        )
        kind, eps_r = _point_gap.situation(height, length, medium)
        gaps.append(
            _point_gap.Gap(
                f"the source on segment {row.segment} (tag {row.tag})",
                float(seg.radius),
                complex(row.impedance),
                kind,
                eps_r,
            )
        )
    omega = 2.0 * math.pi * C_LIGHT / float(result.wavelength)
    memo = solver.__dict__.get("_point_gap_memo")
    if memo is None or memo.get("deck") is not solver.portal_deck:
        memo = solver.__dict__["_point_gap_memo"] = {"deck": solver.portal_deck}
    _point_gap.warn(gaps, omega, freq_mhz, memo)


def _run_records(
    solver: DeckSolver,
    group: ExecuteGroup,
    freq_mhz: float,
    group_index: int,
) -> RunRecords:
    """The compute half of one execute-group block: one solve, then every
    table's rows built as typed records — none of the formatting or presence
    decisions the render half prints under."""
    result = solver.solve_group(group, freq_mhz, group_index)
    wavelength = result.wavelength
    i_source = result.i_source
    aip_rows = []
    for port, global_seg, volts in result.driven:
        current = i_source[port]
        impedance = volts / current if current != 0 else complex(0.0, 0.0)
        admittance = current / volts if volts != 0 else complex(0.0, 0.0)
        power = 0.5 * (volts * np.conj(current)).real
        aip_rows.append(
            AipRow(
                solver.segments[global_seg - 1].tag,
                global_seg,
                volts,
                complex(current),
                impedance,
                admittance,
                float(power),
            )
        )
    _advise_point_gaps(solver, result, aip_rows, freq_mhz)
    # Built ALWAYS, even when `group.pt.suppressed` — the render half owns
    # the presence decision, and building rows nobody prints is the price of
    # a clean split.
    current_rows = _seg_table(
        solver,
        _printed_segments(group.pt, solver),
        result.segment_currents,
        wavelength,
    )
    charge_rows: SegTable | None = None
    if group.pq is not None and group.pq.prints:
        charge_rows = _seg_table(
            solver,
            _charge_segments(group.pq, solver),
            result.segment_charges,
            wavelength,
        )
    return RunRecords(
        result=result,
        aip_rows=tuple(aip_rows),
        current_rows=current_rows,
        charge_rows=charge_rows,
    )


def _seg_table(solver, segments, values, wavelength: float) -> SegTable:
    """The rows `segments` of a per-segment readout ``values`` (global
    order), in wavelengths: each row's centre and length over ``wavelength``,
    the same divisions a row at a time made (momwire#1943)."""
    numbers, tags, centres, lengths = solver.segment_columns()
    if segments is not solver.segments:
        at = np.array([seg.number - 1 for seg in segments], dtype=np.int64)
        numbers, tags, centres, lengths = (
            numbers[at],
            tags[at],
            centres[at],
            lengths[at],
        )
    return SegTable(
        numbers=numbers,
        tags=tags,
        centre_wl=centres / wavelength,
        length_wl=lengths / wavelength,
        values=np.asarray(values)[numbers - 1].astype(np.complex128),
    )


def _render_run_block(
    deck: PortalDeck,
    solver: DeckSolver,
    group: ExecuteGroup,
    freq_mhz: float,
    records: RunRecords,
    group_index: int,
) -> list[str]:
    """The render half of one execute-group block: the blank-line arithmetic
    and section ordering, reading physics only off ``records`` — no compute
    of its own."""
    result = records.result
    wavelength = result.wavelength
    out: list[str] = []
    if group.refilled:
        out += [
            _FREQUENCY_HEADER,
            f"                                FREQUENCY : {freq_mhz:10.4E} MHz",
            f"                                WAVELENGTH: {wavelength:10.4E} Mtr",
            "",
            *_APPROX_INTEGRATION,
            *(
                ["                        THE EXTENDED THIN WIRE KERNEL WILL BE USED"]
                if group.ek
                else []
            ),
            "",
            "",
        ]
    if group.refilled or group.refilled_partial:
        out += [_LOADING_HEADER]
        rows = _loading_rows(group.loads)
        if rows:
            out += [*_LOADING_TABLE_HEADER, *rows]
            if solver.loaded_twice(group_index, group.loads):
                out.append(_LOADED_TWICE)
        else:
            out.append(_LOADING_NONE)
        out += ["", ""]
        out += _environment_lines(group.ground, freq_mhz)
        # The MP advisory sits at column 0 between the environment block and
        # the blanks before MATRIX TIMING, and carries one blank of its own —
        # so a multiprocessing deck shows THREE blanks there and a plain one
        # shows two (fixtures dipole_mp_multiprocessor / dipole_free_space).
        if group.mp is not None and group.mp.parallel:
            out += [group.mp.line(), ""]
        # The launcher's default end cap, withdrawn from a deck it cannot act
        # on (`_nec2_end_cap.launcher_default`): said at column 0 where the MP
        # advisory sits, one blank of its own, and only then -- a deck the cap
        # served, or one run with MOMWIRE_X_NEC2_END_CAP set, prints as before.
        # Not stderr, which NEC2Daemon never drains (see `render_deck`); and
        # not the banner, which is the process's, where this is the deck's.
        withdrawn = getattr(result.solver, "nec2_end_cap_withdrawn", None)
        if withdrawn is not None:
            out += [_nec2_end_cap.withdrawn_notice(withdrawn), ""]
        out += ["", ""]
        out += [
            _MATRIX_TIMING_HEADER,
            f"                               FILL: {result.fill_ms} msec"
            f"  FACTOR: {result.factor_ms} msec",
            "",
            "",
        ]
    out += _network_lines(solver, result, group_index)
    out += [_AIP_HEADER, *_AIP_TABLE_HEADER]
    for row in records.aip_rows:
        out.append(
            fmt_aip_row(
                row.tag,
                row.segment,
                row.volts,
                row.current,
                row.impedance,
                row.admittance,
                row.power,
            )
        )
    suppressed = group.pt is not None and group.pt.suppressed
    if not suppressed:
        out += ["", "", _CURRENTS_HEADER, _CURRENTS_NOTE, "", *_CURRENTS_TABLE_HEADER]
        out += records.current_rows.lines()
    # CHARGE DENSITIES sits between the currents table and the power budget,
    # with two blanks on each side — the oracle's order (momwire#652). It is
    # OFF unless a `PQ` card asked for it, which is the opposite default from
    # the table above, so the guard is "a card said print" and not "no card
    # said suppress".
    if group.pq is not None and group.pq.prints:
        out += ["", "", _CHARGE_HEADER, _CHARGE_NOTE, "", *_CHARGE_TABLE_HEADER]
        out += records.charge_rows.lines()
    pad = " " * 31
    out += [
        "",
        "",
        _POWER_HEADER,
        f"{pad}INPUT POWER   ={result.p_in:12.4E} Watts",
        f"{pad}RADIATED POWER={result.p_radiated:12.4E} Watts",
        f"{pad}STRUCTURE LOSS={result.p_structure:12.4E} Watts",
        f"{pad}NETWORK LOSS  ={result.p_network:12.4E} Watts",
        f"{pad}EFFICIENCY    ={result.efficiency:8.2f} Percent",
    ]
    if group.report is not None:
        # Two blanks before the report, and one MORE after it than a plain XQ
        # block carries — render_deck's own three make the four the oracle
        # prints between the compute-time line and the trailing XQ echo.
        out += ["", "", *_report_lines(group.report, solver, result, freq_mhz), ""]
    return out


def _report_lines(
    card: Card, solver: DeckSolver, result: GroupResult, freq_mhz: float
) -> list[str]:
    """The table one ``RP``/``NE``/``NH`` card asks of a solved run: the
    run's own card's, and a further card's (:func:`_further_table`)."""
    if card.mnemonic == "RP":
        return _pattern_lines(card, solver, result, freq_mhz)
    return _near_field_lines(card, solver, result)


# A further cliff pattern (RP 2 / RP 3) after a GD card read since the run it
# reports on. nec2c prints it over the NEW second medium (oracle 1.17,
# 2026-12-19, an invented GN 2 deck with RP 0 / GD / RP 2); the run's solve
# carries the medium in force when it ran, and the deck reader records none
# for a card that runs nothing, so the table is refused where it would stand
# rather than printed over the old medium. The NEC-4.2 slot refuses the same
# shape (`_nec4._served_shape`).
_FURTHER_CLIFF_AFTER_GD = (
    "RP {mode} after a GD card read since the run it reports on is not "
    "served: this engine answers a further pattern from the run already "
    "solved, and that run did not read the GD card; put the RP card before "
    "the GD card, or repeat an EX card after the GD card so the pattern runs "
    "with it"
)


# What a run or a table can refuse with, printed as the deck's ERROR.
_RUN_REFUSALS = (
    PortalError,
    ValueError,
    NotImplementedError,
    np.linalg.LinAlgError,
    _features.FeatureNotCertified,
)


def _further_table(
    card: Card,
    solver: DeckSolver,
    result: GroupResult,
    freq_mhz: float,
    gd_since_run: bool,
) -> list[str]:
    """A further ``RP``/``NE``/``NH`` card's answer, under its echo: one more
    table of the run before it, read off that run's solve (momwire#1611,
    the plan :func:`~momwire.dropin.nec5._nec4_printout.further_tables`
    shares with the NEC-4.2 slot).

    nec2c prints the card's table and nothing else: no FREQUENCY block, no
    input parameters, currents or power budget (the four decks of
    momwire#1465 in ``tests/fixtures/nec_portal/``). Its spacing is the run's
    own report's, two blanks above the table and four under it; after a
    sweep the table is the last frequency's, as nec2c prints it.
    """
    out = ["", ""]
    try:
        if card.mnemonic == "RP" and card.i(0) in _CLIFF_KIND and gd_since_run:
            raise PortalError(_FURTHER_CLIFF_AFTER_GD.format(mode=card.i(0)))
        out += [*_report_lines(card, solver, result, freq_mhz), ""]
    except (
        PortalError,
        ValueError,
        NotImplementedError,
        np.linalg.LinAlgError,
        _features.FeatureNotCertified,
    ) as exc:
        _append_error(out, exc)
    return [*out, "", "", ""]


def _swept_pattern(
    card: Card, solver: DeckSolver, result: GroupResult, freq_mhz: float
) -> list[str]:
    """The pattern under a swept near field, at one frequency of the sweep
    (momwire#2557), spaced as a run's own report.  A pattern that refuses
    says so here and takes neither the near field nor the sweep with it."""
    out = ["", ""]
    try:
        return [*out, *_report_lines(card, solver, result, freq_mhz), ""]
    except _RUN_REFUSALS as exc:
        _append_error(out, exc)
        return out


@_features.in_context("dropin")
@_features.pragma_scoped
def render_deck(body: str) -> tuple[list[str], list[str]]:
    """(stdout lines, stderr lines) for one deck body — no banner, no ``NX``.

    The banner belongs to the *process*, not the deck: the oracle prints it
    once at start-up and once again right after consuming each ``NX``, in
    anticipation of the next deck (three banners for two decks). ``run_deck``
    and ``main`` add those; this function is the deck's own printout.

    The caller also appends the ``NX`` echo — the sentinel must be emitted
    whether the run succeeded or failed, or SimNEC blocks in ``readLine()``
    forever (grammar doc §2 and §10.1).

    On the sinusoidal basis this launcher takes NEC-2's free-end cap by
    default (``nec2_end_cap``, Steve 2026-11-19): it exists to answer like
    NEC-2. ``MOMWIRE_X_NEC2_END_CAP`` still decides when it is set, ``0`` for
    the no-cap answer and ``1`` for the refusing one.
    """
    if _active_basis_name == _END_CAP_BASIS:
        with _nec2_end_cap.launcher_default():
            return _render_deck(body)
    return _render_deck(body)


# The one basis of this launcher that honours `nec2_end_cap` (the registry's
# `solvers`), and so takes the launcher's default.
_END_CAP_BASIS = "sinusoidal"


# The bases on which this portal refuses a wire listed twice (momwire#2115)
# rather than solving it: every basis it serves but `pulse`, which refuses the
# copy in its own words. The portal's mesh cuts each wire into pieces, so
# #1042's merge catches the copy piece by piece and the pieces at its ends,
# joined differently from their twins', stay in place: Z is singular and the
# printout reads rounding residue (measured 12-06: a parasite listed twice
# prints 50.0 + 47.9j on bs2 where the deck without its copy prints
# 43.5 + 65.6j, and a tee arm listed twice 1832 + 788j on sinusoidal against
# 575 + 784j; bs1, hmatrix, arrayblock and sg read the same way). The
# NEC-4.2 slot refuses the same decks on three of these bases (momwire#2107);
# the NEC-5 slot, which does not cut a card into pieces, merges and answers
# equal to the deck without its copy.
_PORTAL_REFUSES_DUPLICATES = frozenset(NEC2_BASES) - {"pulse"}


def _refuse_duplicate_wires(deck: PortalDeck) -> None:
    """Refuse, in the deck's GW tags, a deck that lists a wire twice (see
    `_PORTAL_REFUSES_DUPLICATES`).  A ``GM`` that moves without copying is no
    duplicate and prints."""
    if _active_basis_name not in _PORTAL_REFUSES_DUPLICATES:
        return
    # Imported on use: the refusal's sentence is the NEC-4.2 slot's, with the
    # portal's middle clause, and one function builds both.
    from ..nec5._nec4 import duplicate_wire_refusal

    sentence = duplicate_wire_refusal(deck.structure, portal=True)
    if sentence is not None:
        raise PortalError(sentence)


@dataclass(frozen=True)
class _PlannedRun:
    """What one execute card runs: the group, the group index its solve is
    answered under, and the ``RP`` card whose pattern prints after a swept
    near field at every frequency (momwire#2557)."""

    group: ExecuteGroup
    index: int
    pattern: Card | None = None
    # A GD card was read after the card that armed the group, so the group
    # does not carry the medium a cliff pattern would need.
    gd_since: bool = False


# nec2c's own two lines (1.3.1), under the echo of an NE/NH card that takes
# the place of one still waiting for its sweep.
_ONE_NEAR_FIELD_CARD = (
    "",
    "  WHEN MULTIPLE FREQUENCIES ARE REQUESTED, ONLY ONE NEAR FIELD CARD CAN BE USED -",
    "  LAST CARD READ WILL BE USED",
)

# The cards that set what a run prints, by the group field they set: read
# while a sweep waits, they govern it.
_PRINT_STATE = {
    "PT": ("pt", PrintControl.from_card),
    "PQ": ("pq", ChargePrintControl.from_card),
    "MP": ("mp", Multiprocessing.from_card),
}


def _sweep_waits(
    cards: tuple[Card, ...], groups: tuple[ExecuteGroup | None, ...], gd_since: bool
) -> bool:
    """Whether the sweep of an ``NE``/``NH`` card waits for a later card:
    ``cards`` are the data cards after it, ``groups`` its later groups.

    It waits for the next execute card, unless an ``FR`` card (a new sweep)
    or the end of the deck comes first: nec2c then prints no answer for the
    card, and this engine runs it at once and prints it.  Nor does it wait
    for an ``RP 2``/``RP 3`` whose ``GD`` card its group did not read: that
    pattern is refused (`_FURTHER_CLIFF_AFTER_GD`), and the near field is not
    to be lost with it.
    """
    for card in cards:
        if card.mnemonic == "FR":
            return False
        if card.mnemonic == "GD":
            gd_since = True
        if card.mnemonic in _EXECUTE_CARDS:
            stale = gd_since and groups[0] is None
            return not (stale and card.mnemonic == "RP" and card.i(0) in _CLIFF_KIND)
    return False


def _plan_runs(
    deck: PortalDeck,
) -> tuple[list[_PlannedRun | None], set[int], set[int]]:
    """``(runs, waiting, replaced)``: what each execute card runs, parallel to
    ``deck.groups``; the echo numbers of the ``NE``/``NH`` cards that leave
    their sweep to the next execute card; and of those that take the place of
    one waiting.

    Under a multi-frequency ``FR`` an ``NE``/``NH`` card runs nothing in
    nec2c.  The next execute card runs the sweep, under the state in force
    there, and prints the near field and then its own table at every
    frequency (momwire#2557).  :func:`_sweep_waits` says when this engine
    does the same.  Every other card runs its own group.
    """
    runs: list[_PlannedRun | None] = []
    waiting: set[int] = set()
    replaced: set[int] = set()
    held: _PlannedRun | None = None
    for number, card in enumerate(deck.data_cards, start=1):
        m = card.mnemonic
        if held is not None and m == "GD":
            held = replace(held, gd_since=True)
        elif held is not None and m in _PRINT_STATE:
            name, read = _PRINT_STATE[m]
            held = replace(held, group=replace(held.group, **{name: read(card)}))
        if m not in _EXECUTE_CARDS:
            continue
        k = len(runs)
        group = deck.groups[k]
        near = m in ("NE", "NH")
        run = None if group is None else _PlannedRun(group, k)
        if held is not None:
            report = card if near else held.group.report
            if near:
                replaced.add(number)
            if run is None:
                run = replace(held, group=replace(held.group, report=report))
            else:
                # New state since the near-field card: the sweep runs under it.
                swept = replace(
                    run.group,
                    freqs_mhz=held.group.freqs_mhz,
                    refilled=True,
                    refilled_partial=False,
                    report=report,
                )
                run = replace(run, group=swept)
            if m == "RP":
                run = replace(run, pattern=card)
            held = None
        if (
            run is not None
            and near
            and len(run.group.freqs_mhz) > 1
            and _sweep_waits(
                deck.data_cards[number:], deck.groups[k + 1 :], run.gd_since
            )
        ):
            held, run = run, None
            waiting.add(number)
        runs.append(run)
    return runs, waiting, replaced


def _further_cards(
    deck: PortalDeck, runs: Sequence[object | None] | None = None
) -> dict[int, int]:
    """``{echo number: run}`` for every further ``RP``/``NE``/``NH`` card of
    the deck, ``run`` the group index of the run it prints one more table of
    (momwire#1611).

    The plan is the NEC-4.2 printout's
    (:func:`~momwire.dropin.nec5._nec4_printout.further_tables`), over this
    printout's echo numbering, the ``DATA CARD No:`` ordinals.  It is asked
    only of a deck with an execute card that runs nothing: the NEC-5 drop-in
    package it lives in is not this launcher's to load for every deck.
    ``runs`` is :func:`_plan_runs`'s list, the deck's own groups by default.
    """
    groups = deck.groups if runs is None else runs
    if all(group is not None for group in groups):
        return {}
    # Imported on use (see above).
    from ..nec5._nec4_printout import further_tables

    executes = [
        (number, card)
        for number, card in enumerate(deck.data_cards, start=1)
        if card.mnemonic in _EXECUTE_CARDS
    ]
    _echo_at, further = further_tables(executes, groups)
    return {number: run for run, cards in further.items() for number, _c in cards}


def _render_deck(body: str) -> tuple[list[str], list[str]]:
    """:func:`render_deck`'s body."""
    out: list[str] = ["", "", ""]
    err: list[str] = []
    try:
        deck = parse_deck(body)
    except _DECK_REFUSALS as exc:
        _append_error(out, exc)
        return out, err

    if deck.reduced_field is not None:
        # The ONLY thing this engine may write to stderr unasked: NEC2Daemon
        # never drains the child's stderr, so anything more can fill the pipe
        # buffer and deadlock the UI (grammar doc §10.9). The advisories the
        # solve raises are warnings, routed by `main` (momwire#2551).
        err.append(f"reducedField:{deck.reduced_field}")

    out.append(_COMMENTS_HEADER)
    out += [f"{_COMMENT_INDENT}{text}" for text in deck.comments]
    out += ["", "", ""]

    try:
        _refuse_duplicate_wires(deck)
        solver = _solver_for(deck)
    except PortalError as exc:
        _append_error(out, exc)
        return out, err
    except (
        ValueError,
        NotImplementedError,
        np.linalg.LinAlgError,
        # A native experimental feature on outside its reach: refused in the
        # registry's sentence, as the NEC-5 shell refuses it (momwire#1971).
        _features.FeatureNotCertified,
    ) as exc:
        _append_error(out, exc)
        return out, err

    out.append(_STRUCTURE_HEADER)
    out += _STRUCTURE_NOTES
    out.append("")
    out += _WIRE_TABLE_HEADER
    out += _structure_rows(deck, solver)
    out.append("")
    junctions = _junction_rows(solver.wires)
    if junctions:
        out += [*_JUNCTIONS_HEADER, *junctions, ""]
    out.append("")
    if not deck.quiet:
        out.append(_SEGMENTATION_HEADER)
        out += _SEGMENTATION_NOTES
        out.append("")
        out += _SEGMENTATION_TABLE_HEADER
        out += _segmentation_rows(deck, solver)
        out += ["", ""]
    out.append("")

    runs, waiting, replaced = _plan_runs(deck)
    reports = _further_cards(deck, runs)
    # The run each further card reads: group index -> (frequency, records) of
    # its last frequency. A run that failed leaves no entry, and a further
    # card of it prints its echo alone: there is no solve to read.
    solved: dict[int, tuple[float, RunRecords]] = {}
    gd_since_run = False
    group_index = 0
    number = 0
    for card in deck.data_cards:
        number += 1
        out.append(fmt_data_card(number, card))
        if card.mnemonic == "GD":
            gd_since_run = True
        if card.mnemonic not in _EXECUTE_CARDS:
            continue
        planned = runs[group_index]
        group_index += 1
        if number in replaced:
            out += _ONE_NEAR_FIELD_CARD
        if number in waiting:
            # The next execute card runs this card's sweep.
            continue
        if planned is None:
            # An execute card with nothing new since the run before it. An
            # XQ is echoed and prints nothing, not even the blank lines a
            # real run is wrapped in; an RP/NE/NH prints its table of that
            # run (momwire#1611).
            run = reports.get(number)
            if run in solved:
                freq, records = solved[run]
                out += _further_table(card, solver, records.result, freq, gd_since_run)
            continue
        group = planned.group
        gd_since_run = planned.gd_since
        out += ["", ""]
        try:
            for i, freq in enumerate(group.freqs_mhz):
                if i:
                    out += ["", ""]
                records = _run_records(solver, group, freq, planned.index)
                out += _render_run_block(
                    deck, solver, group, freq, records, planned.index
                )
                if planned.pattern is not None:
                    out += _swept_pattern(planned.pattern, solver, records.result, freq)
            if reports:
                solved[group_index - 1] = (freq, records)
        except (
            PortalError,
            ValueError,
            # A basis that cannot serve this group's kernel (issue #849 —
            # since momwire 0.27.0 the only such combination is EK with
            # singular enrichment; the Galerkin refusal fell with
            # momwire#246/#287/#299). It is a refusal SimNEC must see as a NEC
            # ERROR, not as a daemon traceback that costs the deck its NX
            # sentinel.
            NotImplementedError,
            np.linalg.LinAlgError,
            # and a native experimental feature outside its reach, wherever
            # the solve asks for it (the deck's solver is built per run)
            _features.FeatureNotCertified,
        ) as exc:
            _append_error(out, exc)
        out += ["", "", ""]
    return out, err


def deck_frame(body: str, terminator: str = "NX") -> tuple[list[str], list[str]]:
    """One deck's stdout frame: printout, the ``NX`` sentinel, trailing banner.

    Card numbering restarts at 1 inside every deck, so the sentinel's ordinal
    is the deck's own card count plus one (grammar doc §1).

    This is also the frame boundary the measurement file is written at (a deck
    is done, its fills are paid), and the boundary a REFUSED deck still counts
    at — it is a deck the session sent, so it belongs in the denominator.

    ``terminator="EN"`` is the standalone variant (#901): the echo names the
    card that actually arrived, and the trailing banner is omitted — genuine
    nec2c reprints its banner only at NX, in anticipation of a next deck that
    EN says will never come.
    """
    global _decks_rendered
    _save_deck(body)
    out, err = render_deck(body)
    echoed = sum(1 for line in out if line.startswith("  DATA CARD No:"))
    out.append(fmt_data_card(echoed + 1, Card(terminator, (), terminator)))
    if terminator == "NX":
        # The oracle reprints its banner right after consuming NX, in
        # anticipation of the next deck; SEEKING ignores it. Reproduced so a
        # resident transcript frames identically (grammar doc §1, §10.8).
        out += list(_banner_lines()[1:])
    _decks_rendered += 1
    _write_cache_stats()
    return out, err


def run_deck(body: str) -> tuple[str, str]:
    """(stdout, stderr) for a single deck run against a fresh process: the
    start-up banner, the deck's frame, and whatever went to stderr.

    "A fresh process" is the shape of the output, not a promise about state:
    this takes no argv and resets nothing, so it answers under whatever engine
    the last :func:`configure_engine` — i.e. the last :func:`main` — left
    selected in THIS process, and stamps that basis on the banner it prints.
    One invocation is one process by design, so mixing the two exported entry
    points is the odd case; :func:`engine_scope` is how to bound it (#587).
    """
    out, err = deck_frame(body)
    return (
        "\n".join([*_banner_lines(), *out]) + "\n",
        ("\n".join(err) + "\n" if err else ""),
    )


# --------------------------------------------------------------------------
# the resident protocol
# --------------------------------------------------------------------------


def _frame_chunks(body: str, terminator: str) -> tuple[str, str]:
    """One deck's answer as the (stdout, stderr) chunks the stream writes —
    :func:`deck_frame` joined exactly as :func:`resident_loop` always wrote
    it, so the seam spelling cannot move a byte."""
    out, err = deck_frame(body, terminator=terminator)
    return "\n".join(out) + "\n", ("\n".join(err) + "\n" if err else "")


def portal_seam() -> Seam:
    """This dialect as a :class:`momwire.serve.Seam` (momwire#719 U4).

    Built per call rather than held as a module constant so the callables
    bind the CURRENT module attributes — the tests monkeypatch
    :func:`deck_frame` and :func:`_banner_lines`, and a seam frozen at import
    time would answer around the patch.

    The frame vocabulary is the grammar's: ``NX`` answers and continues,
    ``EN`` answers and ends the run, and EOF mid-body synthesizes an ``EN``
    exactly as NEC's own card reader does (#458). The answer's error frame
    (``ERROR:`` lines under an unconditional sentinel echo) is
    :func:`render_deck`'s and :func:`deck_frame`'s, which is what keeps the
    :class:`~momwire.serve.Seam` invariant — ``answer`` never raises.
    """
    return Seam(
        name="nec2c",
        greeting=lambda: list(_banner_lines()),
        terminators=_TERMINATORS,
        closing=frozenset({"EN"}),
        eof_terminator="EN",
        answer=_frame_chunks,
    )


_SELFTEST_DECKS = (
    # A free-space dipole, the two-source Y probe, a loaded parasitic pair,
    # and a grounded vertical carrying GD — the four deck shapes a live SimNEC
    # session leans on hardest.
    # EK rides in deck 1 because the live NECSource path ALWAYS sends it —
    # the card whose absence from the bench corpus caused the first live
    # failure (Windows session, 2026-08-08).
    "CE selftest 1\n"
    "GW 1 11 0. -5. 10. 0. 5. 10. 0.001\n"
    "GE 0\nEK\nEX 0 1 6 0 1.\nFR 0 1 0 0 14.0 1\nXQ\nNX\n",
    "CE selftest 2\n"
    "GW 1 11 0. -5. 10. 0. 5. 10. 0.001\n"
    "GW 2 11 3. -5. 10. 3. 5. 10. 0.001\n"
    "GE 0\n"
    "EX 0 1 6 0 1.\nFR 0 1 0 0 14.0 1\nXQ\n"
    "EX 0 2 6 0 1.\nFR 0 1 0 0 14.0 1\nXQ\nNX\n",
    # Deck 3 carried a TL station until #930 made TL out of dialect.  TL is
    # back IN dialect since momwire#456 phase C, but this deck stays as it is
    # and deliberately: what it was really smoking out is a MULTI-WIRE deck
    # with a port on a parasitic element, so it keeps that and takes an LD
    # load — the other card whose port algebra runs outside the fill.  A
    # self-test deck has to SOLVE, and until the network solve lands a TL
    # here would make the start-up self-test refuse.
    "CE selftest 3\n"
    "GW 1 11 0. -5. 10. 0. 5. 10. 0.001\n"
    "GW 2 3 20. -0.5 10. 20. 0.5 10. 0.001\n"
    "GE 0\nLD 0 1 6 6 25. 0. 0.\n"
    "EX 0 2 2 0 1.\nFR 0 1 0 0 14.0 1\nXQ\nNX\n",
    # Deck 4 is the EZNEC-example shape, comma-delimited exactly as
    # NECSource writes it: a ground card followed by GD, the second card
    # whose refusal broke a live session (see SecondMedium). It rides here
    # for the same reason EK rides in deck 1 — so a deployment gate can never
    # pass while a card the live path sends is being refused. Its ground is
    # `GN 1`, which with the `GD` is the MININEC-type ground IDIOM itself:
    # momwire#458 moved this deck to `GN 2` while the pairing refused, and
    # momwire#487 moved it back, so the smoke exercises the shape 41 models in
    # 4nec2's bundle actually take rather than a paraphrase of it.
    "CE selftest 4\n"
    "GW 1 11 0. 0. 0.5 0. 0. 10.5 0.001\n"
    "GE -1\nGN 1\nGD 2,0,0,0,13.,.005,0.,0.\n"
    "EX 0 1 1 0 1.\nFR 0 1 0 0 14.0 1\nXQ\nNX\n",
)


def _selftest(stdout) -> int:
    """Deployment smoke with no files needed (``momwire-nec2c --selftest``).

    The unit suite proves the printout; this proves the PROCESS on the box it
    will actually run on — the resident loop under a real OS pipe, which is
    what a SimNEC session depends on and what matters when the install is a
    bare ``pip install`` with no checkout (e.g. the Windows box, where SimNEC
    launches engines through ``cmd.exe`` and text I/O is CRLF). It spawns
    itself exactly once, feeds four embedded decks down the one process, and
    requires per deck: the banner (first deck only), an ANTENNA INPUT
    PARAMETERS section, and the NX data-card echo sentinel — miss that and a
    live SimNEC hangs forever, which is the failure this exists to catch.
    """
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-m", "momwire.dropin.nec2c"],
        input="".join(_SELFTEST_DECKS),
        capture_output=True,
        text=True,
        timeout=120,
    )
    checks = {
        "process exited 0": proc.returncode == 0,
        "banner present": "VERSION:" in proc.stdout,
        "EK accepted": "EXTENDED THIN WIRE KERNEL" in proc.stdout,
        "GD accepted": any(
            ln.lstrip().startswith("DATA CARD No:") and " GD " in ln
            for ln in proc.stdout.splitlines()
        ),
        "5 solve groups answered": proc.stdout.count("ANTENNA INPUT PARAMETERS") == 5,
        "4 NX sentinels": sum(
            1
            for ln in proc.stdout.splitlines()
            if ln.lstrip().startswith("DATA CARD No:") and " NX " in ln
        )
        == 4,
        "LD loading row present": "SERIES" in proc.stdout,
        "stderr quiet": proc.stderr.strip() == "",
    }

    # One deck per alternate basis: the point is that the entry is wired and
    # answers on THIS box, not that it is fast or converged. The selftest deck
    # is a single small dipole, which for `hmatrix`/`arrayblock` means a
    # near-field-only operator and (for arrayblock) a degenerate element
    # partition that degrades to the parent — the graceful-degradation path,
    # which is exactly the one a smoke test wants to prove never raises.
    def _alt(basis: str, deck: str):
        return subprocess.run(
            [sys.executable, "-m", "momwire.dropin.nec2c", "--basis", basis],
            input=deck,
            capture_output=True,
            text=True,
            timeout=120,
        )

    for basis, suffix in (
        ("sinusoidal", "+sin"),
        ("bs1", "+bs1"),
        ("hmatrix", "+hm"),
        ("arrayblock", "+ab"),
    ):
        alt = _alt(basis, _SELFTEST_DECKS[0])
        checks[f"alt basis answers ({suffix})"] = (
            alt.returncode == 0
            and suffix in alt.stdout
            and "ANTENNA INPUT PARAMETERS" in alt.stdout
        )
    # The Galerkin entries used to be the exception: until momwire 0.27.0 the
    # Galerkin fill refused NEC's extended kernel, and deck 1 carries `EK`
    # precisely because the live NECSource path always sends it, so this check
    # gated the DOCUMENTED refusal frame. momwire#246/#287/#299 implemented
    # the kernel on the Galerkin family (every ground model, non-collinear
    # decks included), so the same two-deck, one-process probe now proves the
    # positive statement: the EK deck ANSWERS, the plain deck answers after it
    # from the same resident engine, and both sentinels survive. Keeping both
    # decks (with and without the card) preserves the session-survival half of
    # the old gate — a traceback on either would cost its NX sentinel.
    galerkin = _alt(
        "sg",
        _SELFTEST_DECKS[0] + _SELFTEST_DECKS[0].replace("EK\n", ""),
    )
    sentinels = sum(
        1
        for ln in galerkin.stdout.splitlines()
        if ln.lstrip().startswith("DATA CARD No:") and " NX " in ln
    )
    checks["galerkin serves EK, session survives"] = (
        galerkin.returncode == 0
        and not any(ln.split()[:1] == ["ERROR:"] for ln in galerkin.stdout.splitlines())
        and sentinels == 2
        and "+sg" in galerkin.stdout
        and galerkin.stdout.count("ANTENNA INPUT PARAMETERS") == 2
    )
    for name, ok in checks.items():
        stdout.write(f"  {'ok  ' if ok else 'FAIL'} {name}\n")
    passed = all(checks.values())
    stdout.write("PASS\n" if passed else "FAIL\n")
    stdout.flush()
    return 0 if passed else 1


def _filename_basis(prog: str) -> str | None:
    """The basis a copy/symlink NAME selects, or None for the plain spelling.

    ``momwire-nec2c-<basis>`` — everything after ``nec2c-`` in the program's
    basename, case-insensitively, with a Windows ``.exe`` stripped first; and
    for a NEC-2D launcher (momwire#2138) everything after ``nec2d-``.
    ``momwire-nec2c`` bare (no trailing ``-``) selects nothing, and so does
    any name without the ``nec2c-`` marker (``python -m momwire.dropin.nec2c``, a
    pytest runner, …). A name ending AT the marker returns ``""``, which is
    an unknown basis rather than no basis. Validation is the caller's: an
    unknown suffix must fail fast at the probe, exactly like an unknown
    ``--basis``.
    """
    return basis_from_program_name(prog, f"{nec2_layout_from_program_name(prog)}-")


def _basis_refusal(name: str, source: str) -> str:
    """The probe-time line for a basis name this front door will not serve.

    Two cases, told apart so the user can act on the right one. A name the
    roster does not know at all is a typo, and the line lists the choices. A
    name `deck.BASES` knows but `deck.NEC2_BASES` does not (razor, momwire#821)
    is a real basis that cannot place a gap where this dialect names one, and
    the line says so in the family's own declared words — the same sentence
    `deck.build_solver` would raise on every deck — so a host that pointed at
    a retired `momwire-nec2c-razor-*` copy learns why at the `-version` probe
    rather than from an ERROR-NEC2C block per solve.
    """
    named = (
        f"--basis {name!r}" if source == "--basis" else f"basis {name!r} from {source}"
    )
    retired = retired_refusal(name)
    if retired is not None:
        return f"{retired} ({named})\n"
    canonical = canonical_basis(name, warn=False)
    if canonical in BASES:
        cls, _kwargs = BASES[canonical]
        return (
            f"{named} does not serve the nec2 dialect, which addresses segment "
            f"centres: {cls.capabilities.refusal('centre_feeds')}\n"
        )
    return f"unknown {named}; choices: {', '.join(sorted(_BASES))}\n"


def configure_engine(
    argv: list[str], stdout, prog: str | None = None
) -> tuple[list[str], int | None]:
    """Read the engine flags off the command line; return what is left.

    ``(rest, code)`` — a non-``None`` ``code`` is an exit status
    whose message has already gone to ``stdout``.

    Split out of :func:`main` (#379) so the shared server reads its command
    line through THIS code and no other: the flags are the engine's identity,
    and an engine reachable two ways whose flags are parsed twice is an engine
    with two dialects. Everything it touches is INVOCATION state — the basis,
    the cache and its two flags are reset here exactly as a fresh process
    would have them — so it must be called ONCE per process. The shared
    server depends on that literally: a per-connection call would empty the
    cross-deck cache the server exists to hold warm.

    Reset on entry and never on exit, for that same reason: there is no
    earlier invocation to hand the process back to. A caller that does run
    this twice in one process — tests, near enough always — bounds the inner
    one with :func:`engine_scope` (#587).
    """
    # --basis rides the necCommand line itself: SimNEC launches engines via
    # `sh -c <command>` / `cmd.exe /c`, so the portal-dialog string can carry
    # arguments — two entries differing only in --basis are two engines. An
    # unknown basis fails FAST and nonzero so the -version probe surfaces the
    # mistake at configure time instead of a silent wrong default.
    #
    # Argument-free selection (momwire#528, from AE6TY's report that the
    # wrapper spelling was the friction): hosts whose engine dialog speaks a
    # FILENAME can select the basis by the NAME of the executable — a copy or
    # symlink called ``momwire-nec2c-<basis>`` (everything after ``nec2c-``,
    # Windows ``.exe`` stripped) IS that engine, no arguments needed. The
    # ``MOMWIRE_NEC2C_BASIS`` environment variable is the fallback for hosts
    # that pass environment instead. Precedence: an explicit ``--basis`` beats
    # the filename beats the environment; every resolved choice still stamps
    # the printout banner, and an unknown name from ANY of the three sources
    # fails fast and nonzero at the probe, naming its source.
    global _active_basis, _active_basis_name, _cache_serving, _cache_stats_path
    global _save_decks_dir, _decks_saved, _active_basis_spelled, _active_layout
    _active_basis = _BASES["bs2"]  # per-invocation default, never sticky
    # The printout layout rides on the program NAME alone (momwire#2138):
    # `nec2d` in it writes LLNL's NEC-2D layout for 4nec2, anything else the
    # nec2c one SimNEC reads.  No flag and no environment variable: a name
    # is what both hosts' engine dialogs choose.
    _active_layout = nec2_layout_from_program_name(
        sys.argv[0] if prog is None else prog
    )
    _active_basis_name = "bs2"
    _active_basis_spelled = None
    _save_decks_dir = None
    _decks_saved = 0
    # The cross-deck cache and its two flags are per invocation for the same
    # reason, and the cache also because entries built under one basis must not
    # outlive it (the key carries the basis, so they could not be served anyway
    # — this just stops them occupying the cap).
    _cache_serving = False
    _cache_stats_path = None
    _reset_solver_cache()
    rest = list(argv)
    # Refused like an unknown --basis, and for its reason: the -version probe
    # is where SimNEC shows the mistake (momwire#1658).
    if "--legacy-probe" in rest:
        stdout.write(f"{REMOVED_FLAG_REFUSAL}\n")
        stdout.flush()
        return [], 3
    explicit = False
    while "--basis" in rest or any(a.startswith("--basis=") for a in rest):
        if "--basis" in rest:
            k = rest.index("--basis")
            name = rest[k + 1] if k + 1 < len(rest) else ""
            del rest[k : k + 2]
        else:
            k = next(i for i, a in enumerate(rest) if a.startswith("--basis="))
            name = rest.pop(k).split("=", 1)[1]
        canonical = canonical_basis(name)
        if canonical not in _BASES:
            stdout.write(_basis_refusal(name, "--basis"))
            stdout.flush()
            return [], 3
        _active_basis = _BASES[canonical]
        _active_basis_name = canonical
        _active_basis_spelled = None if canonical == name else name
        explicit = True

    if not explicit:
        suffix = _filename_basis(sys.argv[0] if prog is None else prog)
        env_name = os.environ.get("MOMWIRE_NEC2C_BASIS")
        if suffix is not None:
            name, source = suffix, "the executable name"
        elif env_name:
            name, source = env_name, "MOMWIRE_NEC2C_BASIS"
        else:
            name = None
        if name is not None:
            canonical = canonical_basis(name)
            if canonical not in _BASES:
                stdout.write(_basis_refusal(name, source))
                stdout.flush()
                return [], 3
            _active_basis = _BASES[canonical]
            _active_basis_name = canonical
            _active_basis_spelled = None if canonical == name else name

    # --cache-stats PATH writes the measurement file (see `_write_cache_stats`)
    # and, on its own, turns the daemon into a COUNTER: every deck is solved
    # fresh exactly as today and the file records how many of them a cache
    # would have served. That is the live experiment the default-off decision
    # is waiting on, and it cannot change an answer because nothing is
    # retained. `--cache` on top of it serves as well as counts.
    #
    # A missing path fails fast and nonzero for the same reason an unknown
    # --basis does: the -version probe is the configure-time moment to catch
    # a malformed portal-dialog line, not the first deck of a live session.
    while "--cache-stats" in rest or any(a.startswith("--cache-stats=") for a in rest):
        if "--cache-stats" in rest:
            k = rest.index("--cache-stats")
            path = rest[k + 1] if k + 1 < len(rest) else ""
            del rest[k : k + 2]
        else:
            k = next(i for i, a in enumerate(rest) if a.startswith("--cache-stats="))
            path = rest.pop(k).split("=", 1)[1]
        if not path or path.startswith("-"):
            stdout.write("--cache-stats needs a file path\n")
            stdout.flush()
            return [], 3
        _cache_stats_path = path

    # --save-decks DIR writes every deck received to DIR (momwire#1080), so a
    # SimNEC circuit scripted in its portal language can be taken out as
    # cards. Off unless asked for; MOMWIRE_NEC2C_SAVE_DECKS is the fallback
    # for hosts that pass environment rather than arguments, and the flag
    # beats it as --basis beats MOMWIRE_NEC2C_BASIS. A directory that does not
    # exist fails fast and nonzero at the -version probe, for --cache-stats'
    # reason: a deck-time failure has no channel to say so.
    save_dir: str | None = None
    while "--save-decks" in rest or any(a.startswith("--save-decks=") for a in rest):
        if "--save-decks" in rest:
            k = rest.index("--save-decks")
            save_dir = rest[k + 1] if k + 1 < len(rest) else ""
            del rest[k : k + 2]
        else:
            k = next(i for i, a in enumerate(rest) if a.startswith("--save-decks="))
            save_dir = rest.pop(k).split("=", 1)[1]
        if not save_dir or save_dir.startswith("-"):
            stdout.write("--save-decks needs a directory\n")
            stdout.flush()
            return [], 3
    if save_dir is None:
        save_dir = os.environ.get("MOMWIRE_NEC2C_SAVE_DECKS") or None
    if save_dir is not None:
        save_dir = os.path.expanduser(save_dir)
        if not os.path.isdir(save_dir):
            stdout.write(
                f"--save-decks: {save_dir!r} is not a directory; create it first\n"
            )
            stdout.flush()
            return [], 3
        _save_decks_dir = save_dir

    # --cache is a bare flag on purpose: it has no parameter to get wrong, and
    # the cap is a constant rather than a knob (see `_CACHE_BYTES_CAP`).
    _cache_serving = "--cache" in rest
    argv = [a for a in rest if a != "--cache"]

    return argv, None


@contextlib.contextmanager
def engine_scope():
    """Bound one engine invocation, so a nested one cannot contaminate it.

    :func:`configure_engine` resets the invocation state on entry and never
    puts it back, and that is the DESIGN rather than an oversight: one
    invocation is one process, so every deck of a SimNEC session is meant to
    run under the basis chosen at launch, and the cross-deck cache is meant to
    stay warm for the whole session. Nothing on the resident path wants a
    per-deck reset — :func:`deck_frame` re-establishing the basis would break
    the session contract the daemon depends on.

    What that contract costs is the odd case: a caller who runs
    :func:`configure_engine` (or :func:`main`) MORE THAN ONCE in one process
    leaks the later invocation's engine into everything that follows, because
    the earlier one has nothing to be restored to. That is a test pattern
    rather than a production one, and it is not hypothetical — it is how seven
    load-carrying fixtures in ``test_portal_differential`` went red during
    momwire#586, each passing alone and failing in the suite, once a gate
    selected a basis that REFUSES what the default serves (#587).

    This is the supported way to bound it, in place of a hand-rolled
    snapshot::

        with engine_scope():
            main(["--basis", "sg"], stdin=deck, stdout=out)
        # the basis, the cache flags and the cache are as they were

    The cache is emptied on exit rather than restored, for the same reason
    ``configure_engine`` empties it on entry: entries built inside the scope
    carry the scoped basis in their key, so they could not be served outside
    it anyway and would only occupy the cap.
    """
    global _active_basis, _active_basis_name, _cache_serving, _cache_stats_path
    global _save_decks_dir, _decks_saved, _active_basis_spelled, _active_layout

    saved = (
        _active_basis,
        _active_basis_name,
        _active_basis_spelled,
        _cache_serving,
        _cache_stats_path,
        _save_decks_dir,
        _decks_saved,
        _active_layout,
    )
    try:
        yield
    finally:
        (
            _active_basis,
            _active_basis_name,
            _active_basis_spelled,
            _cache_serving,
            _cache_stats_path,
            _save_decks_dir,
            _decks_saved,
            _active_layout,
        ) = saved
        _reset_solver_cache()


def resident_loop(stdin, stdout, stderr, solve_lock=None, scope=None) -> int:
    """The banner, then decks off ``stdin`` until it ends. The protocol itself.

    Decks are framed on stdin by an ``NX`` card — no length prefix, no
    sentinel of our own — and the stream is never restarted between them
    (``NEC2Daemon.submit``). ``EN`` also terminates a frame but then ends the
    run, so an unmodified ``.nec`` file redirected in solves and exits (#901);
    SimNEC itself never sends it. A non-empty body still open when stdin ends
    is solved as though it had ended with ``EN``, which is what NEC's own card
    reader does at EOF (#458); a body that is empty or whitespace-only ends
    the run silently.

    Split out of :func:`main` (#379) for the same reason as
    :func:`configure_engine`: the shared server runs one of these per
    connection, over socket file objects, and the ONLY way to guarantee its
    printout is byte-identical to the stock daemon's is for it to be the same
    loop rather than a second copy of it. What "process start-up" means is the
    one thing that differs — for the stock daemon it is the process, for the
    server it is the connection — and that is the caller's business, since it
    is the caller who decides when to call this.

    ``solve_lock`` is a context manager held across the solve, and is how the
    server serialises decks arriving on different connections into one
    thread-pool budget; the stock daemon has one stream and passes nothing.

    Since momwire#719 U4 the loop itself lives in
    :func:`momwire.serve.run_session`, dialect-generic, and this function is
    the portal's spelling of it — same rule as the #379 split one level up:
    the only way to guarantee the served printout is byte-identical is for
    every caller to run the SAME loop. The EOF rule rides along: NEC's card
    reader synthesizes an ``EN`` when input runs out mid-deck and runs what
    it has (#458, observed live in the #413 4nec2 capture); a body of
    nothing but blank lines still runs nothing.

    ``scope`` wraps the seam, and changes no printout byte: this process's
    own stdin, bare or ``- -``, passes
    :func:`momwire.dropin._advisories.deck_scoped`, which makes each structure
    one deck of the process's advisories (momwire#2119, #2551).
    """
    the_seam = portal_seam() if scope is None else scope(portal_seam())
    return run_session(the_seam, stdin, stdout, stderr, solve_lock)


# --------------------------------------------------------------------------
# the launcher shell's call forms (momwire#1611 stage 1)
# --------------------------------------------------------------------------


def file_printout(text: str) -> str:
    """A deck FILE's whole printout: what :func:`resident_loop` writes on
    stdout for ``text`` arriving on stdin, so ``momwire-nec2c in out`` and
    ``momwire-nec2c < in > out`` answer the same text.

    The start-up banner, each structure's frame (and its trailing banner
    after an ``NX``), and the end of the file closing the last deck as
    ``EN`` does (#458).  Line endings are read universally, as a text stdin
    reads them.  Whatever the deck sends to stderr (the ``reducedField``
    line) still goes to this process's stderr.
    """
    out, err = io.StringIO(), io.StringIO()
    resident_loop(io.StringIO(text, newline=None), out, err)
    if err.getvalue():
        sys.stderr.write(err.getvalue())
        sys.stderr.flush()
    return out.getvalue()


def file_refusal(text: str | None, reason: str) -> str:
    """The printout for a deck file the shell could not serve at all (one it
    cannot read, an internal error): the start-up banner and the refusal
    frame :func:`render_deck` prints for a deck it refuses, closed by an
    ``EN`` echo as a standalone deck is."""
    out = ["", "", ""]
    _append_error(out, PortalError(reason))
    out.append(fmt_data_card(1, Card("EN", (), "EN")))
    return "\n".join([*_banner_lines(), *out]) + "\n"


def _shell_forms(args: list[str], stdin, stdout, stderr, en_optional=False) -> int:
    """``in out``, ``- -`` and 4nec2's names, answered by the launcher shell
    every momwire engine shares (:func:`momwire.dropin.nec5._shell.main`) with
    ``dialect="nec2"`` and this module's printout as its front end.

    Imported here and not at the top: SimNEC's resident call, the one every
    session makes, must not pay for the shell's imports.  ``- -`` is
    SimNEC's NEC-2 protocol itself, :func:`resident_loop` on this process's
    stdin and stdout, so a stream answers byte for byte what the bare
    command answers.
    """
    from ..nec5 import _shell

    if _active_layout == "nec2d":
        # The NEC-2D printout (momwire#2138), registered under its own key:
        # the shell reads the deck file as the nec2 front end does but leaves
        # its end to the printout, whose reader closes it as NEC-2D's does.
        from . import _nec2d

        _shell.register_front_end(
            "nec2d",
            _shell.FrontEnd(
                render=_nec2d.file_printout,
                refusal=_nec2d.file_refusal,
                stream=lambda: _nec2d.resident_loop(
                    stdin, stdout, stderr, scope=deck_scoped
                ),
            ),
        )
        return _shell.main(
            args, basis=_active_basis_name, dialect="nec2d", en_optional=en_optional
        )
    _shell.register_front_end(
        "nec2",
        _shell.FrontEnd(
            render=file_printout,
            refusal=file_refusal,
            stream=lambda: resident_loop(stdin, stdout, stderr, scope=deck_scoped),
        ),
    )
    return _shell.main(
        args, basis=_active_basis_name, dialect="nec2", en_optional=en_optional
    )


def _first_line(stdin) -> str | None:
    """The first line on ``stdin``, or ``None`` when it is a terminal or
    cannot be read (a terminal goes straight to the resident loop, as it
    always has: a person typing a deck).  ``None`` too for a stdin that is
    only an iterable of lines, which :func:`resident_loop` also takes: no
    file names arrive that way."""
    if not callable(getattr(stdin, "isatty", None)) or not callable(
        getattr(stdin, "readline", None)
    ):
        return None
    try:
        if stdin.isatty():
            return None
        return stdin.readline()
    except (OSError, ValueError):
        return None


def main(
    argv: list[str] | None = None, stdin=None, stdout=None, stderr=None, prog=None
) -> int:
    """The daemon. ``-version`` probes; otherwise read decks until stdin ends.

    One invocation is one process: :func:`configure_engine` reads the engine
    off the command line once, then :func:`resident_loop` speaks the protocol
    on the process's own stdin/stdout for as long as SimNEC keeps it.

    The other call forms every momwire launcher answers (momwire#1611) go
    through the shared launcher shell with this module's printout:
    ``in out`` writes the deck file's printout to ``out`` (CRLF, as the
    shell writes every printout); ``- -`` is the resident loop itself; and
    with no arguments a stdin whose first line is a file name rather than a
    card (:func:`momwire_serve_client.is_names_line`) is 4nec2's
    ``ENGINE < nec2d.tmp``, the input and output names one per line.

    So the engine this selects is process-global and outlives the call: a
    SECOND ``main()`` in one process is not isolated from the first, and
    neither is a :func:`run_deck` that follows one. Wrap the call in
    :func:`engine_scope` when it has to be (#587).
    """
    argv = sys.argv[1:] if argv is None else argv
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr

    argv, code = configure_engine(list(argv), stdout, prog=prog)
    if code is not None:
        return code

    if any(a.lstrip("-").lower() == "version" for a in argv):
        suffix = _filename_basis(sys.argv[0] if prog is None else prog)
        stdout.write(f"{probe_version(suffix, _active_layout)}\n")
        stdout.flush()
        return 0

    if any(a.lstrip("-").lower() == "selftest" for a in argv):
        return _selftest(stdout)

    # momwire#1611: the call forms every momwire launcher answers.  Paths on
    # the command line (`in out`, or `- -`) go to the shared launcher shell;
    # flags this function does not know are ignored, as they always were.
    positional = [a for a in argv if a == "-" or not a.startswith("-")]
    if positional:
        return _shell_forms(positional, stdin, stdout, stderr)

    # No paths: stdin carries either SimNEC's decks or 4nec2's two file
    # names (`ENGINE < nec2d.tmp`), told apart by the first line.
    first = _first_line(stdin)
    if first:
        if _mech.is_names_line(first):
            names = [_mech.strip_path_line(first)]
            try:
                second = _mech.strip_path_line(stdin.readline())
            except (OSError, ValueError):
                second = ""
            if second:
                names.append(second)
            return _shell_forms(names, stdin, stdout, stderr, en_optional=True)
        stdin = itertools.chain([first], stdin)
    # The loop writes `stderr` itself only the deck's own line (`FF`'s
    # ``reducedField``); its advisories follow MOMWIRE_ADVISORIES, as in every
    # other call form (momwire#2551).
    loop = resident_loop
    if _active_layout == "nec2d":
        from . import _nec2d

        loop = _nec2d.resident_loop
    return _advisories_routed(loop)(stdin, stdout, stderr, scope=deck_scoped)
