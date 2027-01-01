"""Experimental features, how far each is certified, and what happens past that.

Each opt-in feature has one entry in :data:`FEATURES`. Its REACH is the
deepest level of the support hierarchy (``support/hierarchy.toml``, mirrored
in :data:`LEVELS`) at which it is certified; it is certified on levels
1..reach, and stable when its reach is the deepest level. A feature is OFF
unless asked for, by its keyword argument (which wins) or by its environment
variable, ``MOMWIRE_X_<NAME>`` -- except one PROMOTED to on by default
(``default=True``): that one is on wherever it is certified (levels
1..reach) unless the keyword is False or the variable is set to a value that
is not an on value ("0", say), and off by default outside its reach.
Default-on is a separate decision from reach (the maintainer's, recorded in
the entry), and its bar is :data:`DEFAULT_DRIFT_MAX` -- except for one that
CORRECTS the default answer (``corrects``, the issue that measured the off
route unconverged), whose drift is the off route's error.

On outside its reach, a feature is handled by its KIND:

* ``"python"``: a Python route over kernels that have already shipped. It
  runs, and a printout says so on line 2 (:func:`stamp`).
* ``"native"``: new C++ or a new numerical path. It refuses, in one sentence
  naming the feature and the platform (:class:`FeatureNotCertified`).

The standalone executables run only the features their C++ route carries
and whose reach covers their level (``EXE_FEATURES`` in
``standalone/exe_features.h``, which ``scripts/gen_exe_features_header.py``
writes from this module: every feature that reaches an executable; among them momwire#1860's three levers,
reach 9, so every executable but nec42-sinusoidal's, and the one fill-reuse
switch ``pair_reuse``, reach 11, which every executable accepts and maps to
its own route's reuse). One started with any other ``MOMWIRE_X_`` variable
on refuses before it reads a deck (:data:`EXE_REFUSAL`), but for a retired
feature's, which it accepts with the same notice (:data:`RETIRED`).

A feature that each solver family runs in its own way carries one
:class:`FamilyReach` per family (``families``): that family's reach, kind
and drift, as data on the one row. They are not separately switchable: the
feature's keyword and variable turn every family's on and off. Today that
is ``pair_reuse`` (momwire#2063 step 4), whose bspline and razor2p rows
are one switch with one keyword and one variable.
On a family, a NATIVE row outside its reach is withheld (off, and
:func:`withheld` says so) rather than refused: the switch asks for "what
this solver supports here".

Each feature also names the solver FAMILIES that honour it (``solvers``,
keyed on each solver class's ``FEATURE_SOLVER``: :data:`SOLVERS`). A
constructor resolves the ones its family honours through :func:`bind`, and
line 2 names only the features the running solver honours (:func:`stamp`'s
`solver`, from the printout's basis by :func:`basis_solver`): a variable a
solver ignores is neither read by it nor stamped. A feature withheld on the
running family is not named either.

A RETIRED feature (:data:`RETIRED`) has no entry and no route: its flag is
gone, and every caller gets the one answer it left. Its keyword, its
variable and a warm server's ``feature=<name>`` are still accepted, so no
old caller or deck fails; asking for the deleted path prints one notice
(:func:`retired_note`) and is otherwise ignored.

With every feature at its default nothing here changes a byte of line 2:
the stamp names only a feature that is on where its default is off. With every
feature off -- the default-on ones turned off explicitly -- the printout is
the one before they were promoted.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
import sys
import warnings
from dataclasses import dataclass
from types import MappingProxyType

from . import _served
from ._basis_names import canonical_engine

__all__ = [
    "DEFAULT_DRIFT_MAX",
    "ENV_PREFIX",
    "EXE_REFUSAL",
    "FEATURES",
    "LEVELS",
    "SOLVERS",
    "FamilyReach",
    "Feature",
    "FeatureNotCertified",
    "Level",
    "active",
    "basis_solver",
    "bind",
    "certified",
    "check",
    "context_scope",
    "in_context",
    "current_level",
    "pragma_note",
    "pragma_scope",
    "deck_pragmas",
    "default_on",
    "enabled",
    "family",
    "honours",
    "stamp",
    "withheld",
]


@dataclass(frozen=True)
class Level:
    id: str
    description: str


# ``support/hierarchy.toml``'s levels, in its order (level 1 first). Kept here
# rather than read from the TOML at run time because an installed wheel ships
# no repo-root file and the Python floor (3.10) has no tomllib;
# tests/test_features_registry.py holds the two equal.
LEVELS: tuple[Level, ...] = (
    Level("ak-linux-avx2", "antennaknobs on Linux, avx2 variant only: the hosted app"),
    Level(
        "ak-linux-sse2",
        "momwire Python on Linux with the sse2 variant (pre-AVX2 CPUs)",
    ),
    Level("ak-windows", "antennaknobs on Windows, avx2 and sse2"),
    Level(
        "dropin-linux-windows",
        "the Python drop-in engine (NEC-2 / NEC-4.2 / NEC-5 dialects) on Linux"
        " and Windows, avx2 and sse2",
    ),
    Level(
        "macos",
        "antennaknobs and the Python drop-in engine (NEC-2 / NEC-4.2 / NEC-5"
        " dialects) on macOS",
    ),
    Level(
        "exe-nec5-bs2-razor2p-windows",
        "the nec5-bs2 and nec5-razor2p executables on Windows, avx2 and sse2",
    ),
    Level(
        "exe-nec5-bs2-razor2p-windows-mingw",
        "the nec5-bs2 and nec5-razor2p single-file MinGW-w64 (UCRT64)"
        " executables on Windows, avx2 and sse2 in one file (preview)",
    ),
    Level(
        "exe-nec5-bs2-razor2p-linux-macos",
        "the nec5-bs2 and nec5-razor2p executables on Linux and macOS",
    ),
    Level("exe-nec42-bs2", "the nec42-bs2 executable, all platforms"),
    Level("exe-nec42-sinusoidal", "the nec42-sinusoidal executable, all platforms"),
    Level(
        "exe-nec2c-sinusoidal",
        "the nec2c-sinusoidal executable (the NEC-2 portal), all platforms",
    ),
)
DEEPEST = len(LEVELS)

# Features an executable runs as its launcher's own default although the
# feature's reach is short of that executable's level: {feature: level id}.
# Each is a maintainer's named exception, recorded in the feature's entry
# with the gate that certifies it on that executable; the executables' main
# (`feature_runs_here`, under its dialect) carries exactly these.
EXE_LAUNCHER_DEFAULTS: dict[str, str] = {"nec2_end_cap": "exe-nec2c-sinusoidal"}

# A feature the executables carry that only one basis's C++ route runs:
# {feature: that basis}. Every other basis built at a level it reaches
# refuses it, in the refusal's sentence, rather than accepting the variable,
# naming it on line 2 and filling as with it off. crossing_anchors is
# razor2p's fill; nec5-bs2 shares its levels (6 to 8). A carried feature a
# basis neither runs nor has a row for here is accepted there unread and
# left off line 2 instead (`EXE_IGNORED`). The executables read this as
# EXE_FEATURE_BASES in standalone/exe_features.h, which
# scripts/gen_exe_features_header.py writes from this module.
EXE_FEATURE_BASES: dict[str, str] = {"crossing_anchors": "razor2p"}


def _level(level_id: str) -> int:
    """The 1-based number of the level named `level_id`. Every number below
    comes from here, so a re-rank is an edit of the TOML and of LEVELS."""
    for number, level in enumerate(LEVELS, start=1):
        if level.id == level_id:
            return number
    raise KeyError(level_id)


ENV_PREFIX = "MOMWIRE_X_"
# Values that turn a variable on, case-insensitively; anything else (unset,
# empty, "0", ...) is off. The executables' scan uses the same set.
_ON = frozenset({"1", "true", "yes", "on"})

# The variables folded into `pair_reuse`: variable -> (the one that replaces
# it, the release that removed it, or "" for one that was never in a
# release). Its per-family spellings went in 0.100.0 (momwire#2063 step 4).
# bs2's keyed buried cross family had its own opt-in switch on main only, from
# 2026-12-04 until the fold (momwire#2237, Steve 2026-12-05: "Fold cross
# triple into pair reuse"; 12-06: say "never released" rather than deprecate
# it for a release). They are never read as a feature: set non-blank they
# decide nothing, and are named once per process (`_warn_removed_env`).
# The executables read this table as REMOVED_ENV in standalone/exe_features.h
# (generated from here by scripts/gen_exe_features_header.py) and restate both
# sentences; tests/test_features_registry.py holds the sentences equal.
REMOVED_ENV = {
    "MOMWIRE_X_OFFSET_REUSE": ("MOMWIRE_X_PAIR_REUSE", "0.100.0"),
    "MOMWIRE_X_RAZOR_PAIR_REUSE": ("MOMWIRE_X_PAIR_REUSE", "0.100.0"),
    "MOMWIRE_X_CROSS_TRIPLE_REUSE": ("MOMWIRE_X_PAIR_REUSE", ""),
}
REMOVED_ENV_NOTE = "{var} was removed in {since} and is ignored; use {new}"
NEVER_RELEASED_ENV_NOTE = "{var} was never released and is ignored; use {new}"


def removed_env_note(var: str) -> str:
    """The one sentence naming removed variable `var` (:data:`REMOVED_ENV`)."""
    new, since = REMOVED_ENV[var]
    note = REMOVED_ENV_NOTE if since else NEVER_RELEASED_ENV_NOTE
    return note.format(var=var, new=new, since=since)


_removed_env_warned = False


@dataclass(frozen=True)
class Retired:
    """A feature whose flag is gone (CLAUDE.md, "Retirement is a third,
    separate step"): its entry, its route and its tests deleted, its name
    kept here so that every old way of asking for it is still accepted.

    `answer` is what every caller now gets: False for a retired OPT-IN
    feature (its on path was deleted, so everyone gets the default off
    answer), True for a retired default-on one (its off path was deleted).
    Asking for the other value -- the deleted path -- by the keyword, the
    variable (``env``) or a warm server's key prints :func:`retired_note`
    once and is otherwise ignored; asking for `answer` is accepted quietly.
    `path` names, for that notice, what is used instead."""

    name: str
    release: str  # the release that retired it
    issue: int  # the issue that retired it
    answer: bool  # what every caller now gets
    path: str  # what the notice says is used instead
    env: str
    kwarg: str | None = None


# The retired features: {name: Retired}. Read by `bind` (the keyword), by
# every query naming one (`requested`, `enabled`, `check`, `default_on`,
# `certified`, `honours`, `family`, `withheld`: each has a retired answer),
# and by `_warn_removed_env` / `take_retired_env_notes` (the variable; the
# drop-in shell prints the latter on its real stderr); never by `active` or
# `stamp`, so line 2 never names one as a feature. The executables read this table as
# RETIRED_FEATURES in standalone/exe_features.h (scripts/gen_exe_features_
# header.py) and restate the notice; the warm-server clients'
# FEATURE_RETIRED (`momwire_serve_client`, the C client) leave a retired
# name out of the server key, so a call asking for one reaches the server
# every other call does. tests/test_features_registry.py holds them equal.
#
# crossing_table (momwire#1860 L5, opt-in since 2026-11-09): retired in
# 0.110.0 on Steve's call (2026-12-18, momwire#1878: "yes: retire the opt-in
# `crossing_table` now that `crossing_cheb` is the default"). Its error
# against the exact evaluation is a floor near 1e-3 that a finer mesh does
# not lower and a finer table barely does (d4_slant / bs2 at mesh x9:
# 1.1e-3 at lambda/100, 7.0e-4 at lambda/800, a 751 MB table), while the
# default crossing_cheb is within 6.3e-10 of exact (momwire#1878, 12-22).
RETIRED = MappingProxyType(
    {
        r.name: r
        for r in (
            Retired(
                name="crossing_table",
                release="0.110.0",
                issue=1878,
                answer=False,
                path="the default crossing evaluation",
                env="MOMWIRE_X_CROSSING_TABLE",
                kwarg="crossing_table",
            ),
        )
    }
)
RETIRED_NOTE = (
    "{name} was retired in {release} (momwire#{issue}); "
    "the option is ignored and {path} is used"
)


def retired_note(name: str) -> str:
    """The one sentence a request for retired feature `name`'s deleted path
    prints (:data:`RETIRED`)."""
    r = RETIRED[name]
    return RETIRED_NOTE.format(
        name=r.name, release=r.release, issue=r.issue, path=r.path
    )


def retired_env_notes() -> list[str]:
    """The notes the environment asks for: one :func:`retired_note` for each
    retired feature whose variable is set to its deleted path (a value whose
    on-ness is not `answer`), in registry order."""
    notes = []
    for r in RETIRED.values():
        value = _set(r.env)
        if value is not None and (value.lower() in _ON) != r.answer:
            notes.append(retired_note(r.name))
    return notes


_retired_env_noted = False


def take_retired_env_notes() -> list[str]:
    """The environment's retired notes (:func:`retired_env_notes`) for a
    launcher to print on its own stderr, once a process: the first call
    returns them and the later calls, and the library's own
    ``FutureWarning`` for them (:func:`_warn_removed_env`), say nothing."""
    global _retired_env_noted
    if _retired_env_noted:
        return []
    _retired_env_noted = True
    return retired_env_notes()


def _note_retired(name: str, value: object, stacklevel: int = 3) -> bool:
    """Retired feature `name` asked `value` (None: not asked): note it when
    that asks for the deleted path, and return the answer every caller gets."""
    r = RETIRED[name]
    if value is not None and bool(value) != r.answer:
        warnings.warn(retired_note(name), FutureWarning, stacklevel=stacklevel)
    return r.answer


# The executables' refusal, word for word (`feature_refusal` in
# standalone/momwire_razor2p.cpp; the test holds the two equal).
EXE_REFUSAL = (
    "{name} is not certified for this executable; it runs only in the Python route"
)

KINDS = ("python", "native")

# The solver families a feature can name in `Feature.solvers`: each solver
# class's `FEATURE_SOLVER` (BSplineSolver and its H-matrix / array-block
# subclasses "bspline", RazorSolver "razor", SinusoidalSolver "sinusoidal",
# SinusoidalGalerkinSolver "sinusoidal_galerkin").
SOLVERS = ("bspline", "razor", "sinusoidal", "sinusoidal_galerkin")

# The most a default-on feature may move an answer: its declared `drift`
# (|dZ|/|Z|) at or under this, below which a five-figure printout reads the
# same (antennaknobs draws its "(faster)" line here too, LAST_DIGITS_DRIFT).
# A feature that moves the answer more stays opt-in, whatever its reach.
DEFAULT_DRIFT_MAX = 1e-6


@dataclass(frozen=True)
class FamilyReach:
    """What one solver family runs of a feature: its reach (``<=`` the
    feature's), its kind, and the author's measured bound on |dZin|/|Zin|
    on that family (``<=`` the feature's ``drift``). Data only, never a
    switch of its own.

    """

    solver: str
    reach: int
    kind: str
    drift: float


@dataclass(frozen=True)
class Feature:
    name: str
    reach: int
    env: str
    kind: str
    issue: int
    since: str  # ISO date the opt-in landed on main
    kwarg: str | None = None
    # Older spellings of the variable, still honoured. The canonical
    # ``env`` wins when both are set.
    aliases: tuple[str, ...] = ()
    # The files that are this feature's alone (globs, from the repo root).
    # A pull request touching one is FEATURE work: it must pass the PR jobs
    # of levels 1..reach, and no more (scripts/support_matrix.py). A file
    # the feature shares with stable code (bspline.py, razor.py) does not
    # belong here: a change to it is a stable-path change.
    paths: tuple[str, ...] = ()
    # What a front end shows for it (momwire#1869): `label` is short checkbox
    # text, `summary` a sentence or two for the hover, and `offer` whether the
    # switch alone is worth exposing per request (False where it needs the
    # front end's data, or is folded into another feature). `drift` is the
    # author's measured upper bound on the relative change in input
    # impedance, |dZ|/|Z|, with the feature on against off on its own decks:
    # declared, never inferred at run time, so a front end draws its own line.
    label: str = ""
    summary: str = ""
    drift: float = 1.0
    offer: bool = False
    # On by default wherever it is certified (levels 1..reach): promoted by
    # the maintainer, in its own PR, with drift <= DEFAULT_DRIFT_MAX. The
    # keyword False, or the variable at a value that is not on ("0"),
    # still turns it off. Outside its reach the default is off.
    default: bool = False
    # One row per solver family that runs it in its own way (`FamilyReach`):
    # per-family reach, kind and drift, as data. A
    # family with no row runs the feature at the feature's own reach, kind
    # and drift.
    families: tuple[FamilyReach, ...] = ()
    # The solver families that honour it (`SOLVERS`; momwire#1980): the ones
    # whose constructor resolves it (`bind`, for a feature with a kwarg) or
    # whose fill reads it where it runs (one without). A solver outside this
    # set ignores the variable and the kwarg, and line 2 does not name it
    # (`stamp`). tests/test_feature_solvers_1980.py holds it to the code.
    solvers: tuple[str, ...] = ()
    # Whether a deck may ask for it in a comment card (`CM momwire: <name>`,
    # :func:`deck_pragmas`): the drop-ins and the executables then read the
    # pragma as if this feature's variable were set on for that deck alone.
    # Only for a feature that cannot change the printed answer (`drift` <=
    # DEFAULT_DRIFT_MAX) and that a route declines rather than refuses
    # where it cannot serve the deck; never a thread, path or approximate
    # one. The maintainer marks it, in its own PR.
    pragma: bool = False
    # The issue whose measurement shows the off route UNCONVERGED, for a
    # feature that corrects the answer rather than approximating it (0:
    # none), promoted or still opt-in (feed_break, momwire#2407, Steve
    # 12-18). Its `drift` is then the off route's measured error against
    # the converged answer, which the feature reaches, so DEFAULT_DRIFT_MAX
    # does not bound it: the bar is the convergence evidence in the entry.
    # The maintainer's call, in its own PR. Never a pragma, and never a
    # "faster" switch to a front end: it moves the printed answer, toward
    # the converged one, and a front end labels it "more accurate".
    corrects: int = 0
    # The basis names (canonical, `_basis_names`) of a family in `solvers`
    # on which the feature can never act, so line 2 does not name it there
    # (`stamp`): the family honours it, but nothing it changes exists on that
    # basis, and the answer is the off answer bit for bit. feed_break on bs1:
    # a degree-1 spline is C0 at every knot already.
    inert: tuple[str, ...] = ()
    # Line 2 names this feature only where a solve since the last header
    # recorded it acting (`_served.record_feature`, `_served.acted`), not
    # wherever it was tried: a feature that acts or not by the deck itself,
    # and whose not acting is the off answer bit for bit, as `inert` is per
    # basis. feed_break (momwire#2407): a port the guard declines, or the
    # NEC-5 seam's knot feeds (already node gaps), break nothing. Outside a drop-in's record (`_served.scope`) nothing is known
    # and it is named as tried.
    stamp_acted: bool = False

    @property
    def stable(self) -> bool:
        return self.reach == DEEPEST


FEATURES: dict[str, Feature] = {
    f.name: f
    for f in (
        # Each congruent pair's fill once, the rest copied: the one fill-reuse
        # switch (momwire#1982; one name since momwire#2063 step 4). Every
        # solver takes `pair_reuse=`, and MOMWIRE_X_PAIR_REUSE turns on the
        # reuse it supports; False turns all of it off.
        #
        # BSplineSolver (momwire#2063): the Galerkin fill finds its own
        # classes of (observer segment, source segment) pairs on the common
        # core (`_bspline_pair_reuse_core.h`) and evaluates each class's
        # moments once with the shipped off-edge kernel; its same-edge pairs
        # are keyed apart, each class the same-edge routine's (step 3); a
        # level edge's own image pairs key on the edge's h, the offset and
        # the height (momwire#2180), the general key's quanta being finer
        # than a long wire's lengths' rounding; its
        # Sommerfeld remainder has a plan of its own (step 2b), its segment
        # pairs keyed by the plane's invariants, each class evaluated once by
        # the fused remainder kernel, and a deck its cap would decline
        # declines on a sample before its census (momwire#2159); a front
        # end's edge-pair hint (PRs #1810,
        # #1811) is read as on. A bs2 frequency sweep with a served plan runs
        # per frequency to read it, the plan built once for the sweep: the
        # batched sweep reads none (momwire#2172). The same switch fills a
        # uniform edge's same-edge regularised moments by segment offset, in
        # their Toeplitz form (PR #1815, what was `offset_reuse`): inert where
        # the census serves the direct fill (the class values' regularised
        # part is the dense routine's), it pays where no plan does: the
        # near-image fixup of a long grazing wire (a 40 m wire 2 cm over PEC,
        # 1500 segments: 32 % of the fill beside the census), a long wire's
        # same-edge blocks when the census declines, the buried fill.
        # And the buried fill's CROSS family (above x below, momwire#2237
        # step 6; its own switch `cross_triple_reuse` until Steve's
        # 2026-12-05 "Fold cross triple into pair reuse"): keyed on its own
        # evaluation unit, the node-pair triple (rho_eff, z, z') rounded on
        # this family's key (2^-KEY_BITS of the triple's largest magnitude),
        # a triple whose rounded key an earlier one of the same fill holds
        # takes that representative's six values (`_crossing_fill.
        # _TripleKeys`, `_triple_keys_core.h`). A radial field's rotated
        # twins are then one evaluation; the far blocks' dense-or-ACA route
        # counts keyed rho, so twin blocks take one route, and the keyed fill
        # plans no sheets. A fill whose sample of near pairs would merge too
        # little (an asymmetric field, a deck printed to a few decimals)
        # declines to the exact fill, bit for bit (`_keyed_pays`). The
        # executables' crossing serve (`_bspline_crossing_core.cpp`) keys it
        # the same way off the same switch, Python's Z to the bit
        # (tests/test_cross_triple_reuse_cxx_2237.py), and a buried radial
        # deck carrying the pragma (tests/fixtures/bs2_buried_cross_reuse_2237)
        # holds the executables to the launcher on every level's fixture
        # gate.
        #
        # RazorSolver (momwire#1971, what was `razor_pair_reuse`): the fill
        # finds its own classes of (centroid observer, source segment) pairs,
        # the direct and image moments keyed on what the kernel reads and the
        # composing ground's remainder on the height-aware key, evaluates one
        # representative per class with the shipped kernels and gathers the
        # rest, in Python and in nec5-razor2p (one C++ core).
        #
        # SinusoidalSolver (momwire#1911): the point-matched fill finds its
        # own classes of (observer, source) pairs and evaluates each one's
        # field tensors once with the shipped kernel, free space and PEC
        # image: one C++ copy on the common reuse core
        # (`_sin_pair_reuse_core.h`, momwire#2063), which the Python route
        # and the nec42-sinusoidal and nec2c-sinusoidal executables both run.
        #
        # Reach 11, every level: every Python route and drop-in, and every
        # executable, each of which accepts MOMWIRE_X_PAIR_REUSE and runs its
        # own basis's reuse in its C++ fill, at the launcher's bytes. On a
        # family the row in `families` says how far that family's reuse is
        # certified, and line 2 says so (`stamp`). Still off by default and
        # not offered.
        Feature(
            name="pair_reuse",
            reach=11,
            env="MOMWIRE_X_PAIR_REUSE",
            solvers=("bspline", "razor", "sinusoidal"),
            kind="python",
            issue=1809,
            since="2026-11-04",
            kwarg="pair_reuse",
            paths=(
                "src/momwire/_sin_pair_reuse.py",
                "src/momwire/_bspline_pair_reuse_core.cpp",
                "src/momwire/_bspline_pair_reuse_core.h",
                "src/momwire/_razor_pair_reuse_core.cpp",
                "src/momwire/_razor_pair_reuse_core.h",
                "src/momwire/_pair_reuse_core.cpp",
                "src/momwire/_pair_reuse_core.h",
                "tests/test_pair_reuse_1809.py",
                "tests/test_offset_reuse_1809.py",
                "tests/test_razor_pair_reuse_1971.py",
                "tests/test_razor_reuse_rows_2144.py",
                "tests/test_one_reuse_switch_2063.py",
                "tests/test_sin_pair_reuse_1911.py",
                "tests/test_sin_pair_reuse_ground_1970.py",
                "tests/test_sin_pair_reuse_canonical_1969.py",
                "tests/test_sin_pair_reuse_small_deck_1969.py",
                "tests/test_pair_reuse_contract_1982.py",
                "tests/test_pair_reuse_chunked_2020.py",
                "tests/test_bs2_fused_assembly_2166.py",
                "tests/test_bs2_image_reuse_shared_2063.py",
                "tests/test_bs2_image_edge_key_2180.py",
                "tests/test_bs2_remainder_plane_reuse_2063.py",
                "tests/test_bs2_remainder_sample_2159.py",
                "tests/test_sin_pair_reuse_fold_census.py",
                "tests/test_sin_pair_reuse_cxx_1911.py",
                "tests/test_sin_pair_reuse_1916.py",
                "tests/test_sin_pair_reuse_shared_1916.py",
                "tests/test_sin_pair_reuse_allowance_2123.py",
                "tests/test_sin_pair_reuse_keys_1982.py",
                "tests/test_cross_triple_reuse_2237.py",
                "tests/test_cross_triple_reuse_cxx_2237.py",
                "tests/test_feed_break_reuse_2407.py",
                "tests/fixtures/bs2_buried_cross_reuse_2237/*",
            ),
            label="pair reuse",
            summary=(
                "Fills each repeated pose of a pair of segments once and copies "
                "the rest. Every solver finds its own classes, in free space and "
                "over a perfect or finite ground, on decks large enough to pay "
                "for the search; bs2's include a wire's own pairs, one class per "
                "segment offset, and over a field of buried radials the entries "
                "between the wires above and below the ground."
            ),
            # The worst of the families' below (razor2p's and bs2's).
            drift=2e-9,
            offer=False,
            pragma=True,
            families=(
                # bspline: reach 9, the Python routes and drop-ins (levels 1
                # to 5, macOS included: Steve, 2026-11-25) and the nec5-bs2
                # and nec42-bs2 executables (levels 6 to 9), whose C++ fill
                # runs the census and the Toeplitz form at the launcher's
                # bytes (momwire#2063). Not 10 or 11: those executables have
                # no bs2 route.
                #
                # |dZin|/|Zin| against the flag-off fill, the census and the
                # Toeplitz form together, both routes assembling Z from the
                # class values tile by tile (momwire#2166; the tensor route
                # since the follow-up to momwire#2063 step 3, whose sum order
                # is the windowed assembler's, not `assemble_Z`'s): 1.0e-11
                # or less over the step-2a decks (Yagis of one and two edges,
                # a V-bent Yagi, a vertical stack), a 1200-segment Yagi, a
                # 36-edge loop and two collinear edges, free, PEC, refl-coef
                # and Sommerfeld; 1.0e-11 and 1.3e-13 on antennaknobs'
                # 10-element Yagi at 180 and 120 segments a wire, 2.8e-12 on
                # its fan dipole flat and drooped, free and Sommerfeld;
                # 4.5e-12, 3.3e-12 and 2.3e-13 on the 10-element Yagi,
                # 3.5-wavelength long wire and 32-radial vertical decks.
                # With the level-edge image key (momwire#2180), over
                # Sommerfeld: 1.6e-11 on antennaknobs' long wire (N 180,
                # 2,507 segments; 1.4e-12 under the general key), 9.2e-12
                # and 9.5e-14 on its uniform-cores Yagi at 180 and 120,
                # 2.7e-12 on the Yagi at 120 with its own cores, 5.7e-12 on
                # its 16-radial vertical, 1.7e-12 on the fan dipole flat.
                # Outside 5e-10, the bound every other deck holds: the #1971
                # hairpin (cond(Z) ~7e9, its bridge's pairs all near singles
                # at their own bits) moves 1.5e-9 over refl-coef, 1.0e-9 over
                # PEC and 5.0e-10 free, of which the sum order alone is
                # 1.3e-9, 8.9e-10 and 7.0e-10 (its flag-off Z through the
                # windowed assembler), and its two flag-off routes differ by
                # 2.3e-8. 2e-9 is the hairpin's with 1.3x margin. Outside it,
                # recorded: a 40 m wire 2 cm over PEC (1500 segments, its
                # near-image block analytic) moves 2.8e-9, where its off fill
                # moves 1.05e-8 between its tensor and chunked routes; a
                # 0.3 m square loop at 137 kHz (440 segments, the tensor
                # route) moves 5.2e-7, of which the sum order alone is
                # 5.7e-7, where its off fill moves 5.8e-7 translated 3.7 m.
                #
                # The keyed buried cross family (momwire#2237 step 6, folded
                # in 2026-12-05) stays inside that bound: pair_reuse on
                # against off, everything pair_reuse does in the buried fill
                # together, on scratch/2237-triple-memo's ten invented decks
                # (Haswell, the NEC-5 drop-in, avx2): 8.5e-11 on 16 sloped
                # radials with a C2v head, 7.0e-11 on 32 radials, 1.4e-11 on
                # 16 (one and two radii), 1.6e-11 / 7.0e-12 on 8, 3.8e-14 on
                # momwire#2192's stub shape, and 2.8e-15 where every main
                # sandwich declines (an asymmetric field, a deck printed to 6
                # decimals: the same-edge Toeplitz form alone). It was
                # declared 3e-10 as its own switch; 2e-9 holds it.
                #
                # THE NEAR KEY and THE TIER TAG (momwire#2407: a near pair of
                # two edges keyed on its invariants' exact bits, a tier tie on
                # its own tier) stay inside it: pair_reuse on against off, the
                # cost rule off, flag off and feed_break on, Haswell avx2: a
                # 5-element stepped-taper Yagi (373 segments) 6.6e-13 .. 7.7e-13,
                # rotated 0.3 rad 4.8e-13 .. 5.5e-13, a 16-dipole row (656 / 672
                # segments) 5.4e-15 .. 9.7e-14 at the axis, off it and
                # rotated; the plan before them, 4.4e-14 .. 7.7e-13.
                FamilyReach("bspline", reach=9, kind="python", drift=2e-9),
                # razor: reach 8, every Python route and the nec5 executables
                # (levels 6 to 8; nec5-razor2p's route). Not 9 or 10: the
                # nec42 executables have no razor2p route. Native: outside its
                # reach the switch leaves it off (`withheld`).
                #
                # |dZin|/|Zin| against the flag-off fill, the worst over every
                # frequency, the extended kernel on (the NEC-5 shell's), each
                # deck with exact_kernel auto / True / False (Python route,
                # Rocketlake, momwire#1971):
                #
                #   the six benchmark decks (1097-2535 segs, 13 frequencies):
                #     gsky_m24 2.6e-13 (Sommerfeld), fd_h51 2.6e-13, sky_m24
                #     2.0e-13, p_m24 1.9e-13, gfd_h51 1.5e-13 (Sommerfeld),
                #     fd_h27 3.9e-14;
                #   tiny bridges, h < a (a 2 mm hairpin, 21-segment bridge):
                #     3.1e-12 free, 3.7e-12 Sommerfeld, 3.4e-12 translated
                #     3.3 m (each with exact_kernel False; 1.4e-12 auto /
                #     True); a folded dipole, a shorted stub, a thick
                #     monopole: <= 1.3e-13;
                #   close-spaced two-wire lines (10 m, 1 mm wire, 2.1 to 12 mm
                #     apart, 41 to 161 segments a side, free / PEC /
                #     Sommerfeld, at the origin and translated 3.3 m): 4.3e-10
                #     at the worst (2.1 mm, 41 segments, free, exact_kernel
                #     False), 4.2e-10 at 2.5 mm, 1e-10 at 6 mm, 4e-11 at 12 mm.
                #
                # The lines' drift is the fill's own rounding, not a wrong
                # class: the flag-off fill moves as much when the same deck is
                # translated 3.3 m (up to 9.4e-10 at 2.1 mm), the pairs differ
                # from their representatives only by coordinate rounding
                # (KEY_BITS), and `verify` passes. 2e-9 is about 5x the worst.
                FamilyReach("razor", reach=8, kind="native", drift=2e-9),
                # sinusoidal: every level. The class map moves Z itself by
                # ~1e-12 relative to its largest entry, and the solve
                # amplifies that at the feed. Measured over every frequency of
                # the 11-16 reuse ladders (13 each; gsfd_* 101), dense:
                #   free space (Rocketlake, main 816ccd5b): p_m24 2.15e-10,
                #     sky_c24 7.6e-11, sky_m24 6.6e-11, fd_h51 9.6e-12;
                #   finite ground (Skylake, the momwire#1970 change): gsky_m24
                #     9.9e-11 (Sommerfeld), 8.2e-11 (reflection coefficient);
                #     gfd_h51 1.0e-11 / 4.1e-12; gsky_m12 7.9e-12; every other
                #     gfd_*, gsfd_*, gsky_m6 6.1e-12 or less.
                # 5e-10 is the worst (p_m24) with about 2x margin.
                FamilyReach("sinusoidal", reach=11, kind="python", drift=5e-10),
            ),
        ),
        # The transmitted (below->above) grid blended from frequency anchors
        # on a lattice fixed in metres (momwire#1847), so a sweep shares its
        # tables: the shipped evaluator, interpolated in ln f. Ported to the
        # C++ buried route (`somm_trans::anchored_grid`, in process only, no
        # disk store) so the executables can carry it once reach is raised;
        # it has no EXE_FEATURES row, so today they refuse it.
        #
        # `drift` is the survey's worst with 2.3x margin (momwire#2022): flag
        # on against off, |dZin|/|Zin|, 326 served sweep points on bs2,
        # sinusoidal and sinusoidal Galerkin, each counted as served.
        #
        #   wires 1-50 cm either side of the interface   1.3e-8  (sinusoidal)
        #     the same, bs2                              4.7e-9
        #   10 % lattice-phase sweep, m6_close's shape   1.2e-9
        #   band sweeps to +- 25 %                       4.1e-9
        #   repo fixtures (transmitted_mixed)            8.7e-10
        #   dipole over a buried wire                    8.6e-10
        #   long reach, soils 2/0.0001 to 15/0.1         1.2e-10
        #   vertical over a screen, two depths           2.8e-11
        #
        # Crossing decks never reach this grid. A long deck over a very
        # shallow source declines, and the exact grid serves it.
        #
        # bs2 is no longer named (momwire#2354): its detached decks take the
        # crossing serve, which reads no transmitted grid, so the feature had
        # nothing left to act on there, and BSplineSolver no longer takes
        # the keyword.
        Feature(
            name="transmitted_anchors",
            reach=1,
            env="MOMWIRE_X_TRANSMITTED_ANCHORS",
            solvers=("sinusoidal", "sinusoidal_galerkin"),
            kind="python",
            issue=1847,
            since="2026-11-07",
            kwarg="transmitted_anchors",
            paths=(
                "src/momwire/_transmitted_anchors.py",
                "tests/test_transmitted_anchors_1847.py",
                "tests/test_transmitted_anchors_cxx_1847.py",
            ),
            label="share buried tables across a sweep",
            summary=(
                "Over buried wires, build the table that carries fields up through "
                "the ground once for a band and blend it at each frequency, instead"
                " of rebuilding it at every point."
            ),
            drift=3e-8,
            offer=True,
        ),
        # The point-matched sinusoidal fill's complex-k field tensor on the
        # complex Galerkin fill's staged rows (momwire#1849): a new C++ path,
        # close to the scalar kernel and not bit-identical to it.
        Feature(
            name="point_cplx_staged",
            reach=1,
            env="MOMWIRE_X_POINT_CPLX_STAGED",
            solvers=("sinusoidal",),
            kind="native",
            issue=1849,
            since="2026-11-07",
            kwarg="point_cplx_staged",
            paths=("tests/test_point_cplx_staged_1849.py",),
            label="vectorised buried fill",
            summary=(
                "Fill the entries between buried wires with the vectorised kernel "
                "the Galerkin solver uses, several times faster on a large radial "
                "screen."
            ),
            drift=1e-11,
            offer=True,
        ),
        # The near-interface column twin's factored route (momwire#1860 L1):
        # on a grid-shaped column each exponential factor once per distinct
        # z and z', the product per member. A new C++ path, a few ulp from
        # the member route and not bit-identical to it. Reach 9: the
        # nec5-razor2p, nec5-bs2 and nec42-bs2 executables carry it
        # (the ports of #1860's measurement build). On by default since
        # 2026-11-15 (Steve), as is height_sheet_recal: certified through
        # level 9, and level 10's nec42-sinusoidal route has no column twin
        # to factor.
        Feature(
            name="factored_columns",
            reach=9,
            env="MOMWIRE_X_FACTORED_COLUMNS",
            solvers=("bspline", "razor"),
            kind="native",
            issue=1860,
            since="2026-11-08",
            kwarg="factored_columns",
            paths=("tests/test_factored_columns_1860.py",),
            label="factored rod columns",
            summary=(
                "Where a buried rod crosses the ground under a vertical (an EFHW "
                "with a ground rod), fill the rod's column of entries by shared "
                "factors instead of one by one."
            ),
            drift=1e-11,
            offer=True,
            default=True,
        ),
        # The near-interface height-sheet census recalibrated (momwire#1860
        # L2): a horizontal wire's rows on a height sheet at their measured
        # worth, and heights a few ulp apart taken as one sheet. The shipped
        # sheets and twin, a different split between them. Reach 9, as
        # factored_columns.
        Feature(
            name="height_sheet_recal",
            reach=9,
            env="MOMWIRE_X_HEIGHT_SHEET_RECAL",
            solvers=("bspline", "razor"),
            kind="python",
            issue=1860,
            since="2026-11-08",
            kwarg="height_sheet_recal",
            paths=("tests/test_height_sheet_recal_1860.py",),
            label="shared near-ground tables",
            summary=(
                "Build one table for a wire just above the ground (a low "
                "counterpoise over a ground rod) and read it from both parts of the"
                " fill, instead of computing those entries twice."
            ),
            drift=1e-9,
            offer=True,
            default=True,
        ),
        # bs2's crossing route fills the above x above Sommerfeld remainder
        # at the no-rod deck's rule (momwire#1860 B1): the base order plus
        # #1189's raised pairs (c = 4, graded panels from q = 16), the
        # crossing node's band at the cross block's order, where the route
        # before it took ONE fixed order, q = max(n_qp_sommerfeld, 6) = 6,
        # for every above pair. The shipped kernels, a different quadrature.
        # Reach 9: the two bspline executables carry it; nec5-razor2p's
        # accepts the variable and, as Python's razor2p, ignores it.
        #
        # On by default since 2026-12-08 (Steve, momwire#2298): the q = 6
        # route is not converged on a radial field, and B1 is. A deck with
        # no crossing never enters either route, and one with fewer than
        # `_below_interface._B1_MIN_ABOVE_SEGS` (64) above segments keeps
        # q = 6, where it is within 1e-7 of B1 on every such fixture. A deck
        # whose B1 pairs go on graded panels reads the whole grid view; B1
        # declined those until the promotion. The evidence (Rocketlake, the
        # NEC-5 drop-in, |dZin|/|Zin|; the reference is B1 with c x4):
        #
        #   deck (invented)              q = 6 vs ref   B1 vs ref
        #   32 radials, 0.15 m hub        1.0e-2         4.5e-8
        #   16 radials                    2.0e-2         2.7e-8
        #   64 radials                    4.8e-3         2.3e-8
        #   32 radials, mesh x2           5.1e-3         1.6e-8
        #   8 radials (reuse fixture)     5.2e-2         6.8e-8
        #   WA7ARK ground-rod EFHW        8.2e-5         1.5e-10
        #   rod Beverage                  7.0e-7         5.3e-7
        #
        # and every other crossing fixture in tests/ under 1e-7 either way.
        # So `drift` is the q = 6 route's error, not B1's (`corrects`): over
        # DEFAULT_DRIFT_MAX by design. MOMWIRE_X_CROSSING_ABOVE_RULE=0, or
        # the keyword False, is the q = 6 route, bit for bit as before.
        Feature(
            name="crossing_above_rule",
            reach=9,
            env="MOMWIRE_X_CROSSING_ABOVE_RULE",
            solvers=("bspline",),
            kind="python",
            issue=1860,
            since="2026-11-09",
            kwarg="crossing_above_rule",
            paths=("tests/test_crossing_above_rule_1860.py",),
            label="converged above-ground rule at a crossing",
            summary=(
                "On a deck where a wire crosses the ground, fill the above-ground "
                "pairs with the per-pair rule used when nothing crosses, raising "
                "the order where wires come close to the ground, instead of one "
                "fixed order. On by default in bs2: over a buried radial field the"
                " fixed order left the input impedance up to a few percent off "
                "the converged answer. Turning it off gives that older answer."
            ),
            # The q = 6 route's measured error (8 radials, 5.2e-2), with
            # margin: the size of the move a promotion-day printout shows.
            drift=6e-2,
            offer=True,
            default=True,
            corrects=2298,
        ),
        # The near-interface sheets' build weights retuned (momwire#1956):
        # the plane and height census at a lower node weight than the 0.15
        # measured with every sheet built from scratch, so a crossing deck's
        # radial plane (and a low wire's height) is read from a sheet where
        # the shipped census computes each row. The shipped sheets and
        # twin, a different split between them; the weights are constants,
        # so the plan is still never decided on what is cached. Opt-in:
        # its cost is a cold process's first sheet build, which a small
        # deck pays without the warm gain.
        # Reach 8 (momwire#1956 promotion, 2026-11-17): the two nec5
        # executables carry it (their C++ census reads the same two
        # constants, `ni_eval::sheet_build_weight`); the nec42-bs2
        # executable (level 9) does not, and refuses it.
        Feature(
            name="crossing_sheet_retune",
            reach=8,
            env="MOMWIRE_X_CROSSING_SHEET_RETUNE",
            solvers=("bspline", "razor"),
            kind="python",
            issue=1956,
            since="2026-11-16",
            kwarg="crossing_sheet_retune",
            paths=("tests/test_crossing_sheet_retune_1956.py",),
            label="more near-ground tables",
            summary=(
                "Read more of the entries between wires above and below the "
                "ground from cached tables (a buried radial screen's, a low "
                "wire's), instead of computing each. Faster once the tables "
                "are cached; the first solve in a fresh process builds them."
            ),
            # |dZin|/|Zin| against off, every run (frequency) of every deck
            # in tests/fixtures with a ground card (168) and the momwire#1956
            # scoping decks, both executables' C++ twin
            # (Skylake, T4): at most 6.2e-13 (fat_hub, nec5-razor2p;
            # nec5-bs2 3.2e-13), the plane sheets' own interpolation error
            # where a row moves from the column twin to a sheet. Deeper and
            # higher in frequency the plan takes more planes (2 -> 51-75) and
            # the error grows with them: a 16-radial hub at 1.5 m, 28 MHz,
            # 2.5 m radials and vertical measures 9.77e-12 on razor2p
            # (1.2e-13 nec5-bs2), 3.0 m at 14 MHz 6.15e-12, 5.0 m at
            # 14 MHz 3.65e-12; the same to the bit on Haswell and Skylake.
            # (Those figures are the Python route's, on the dict-built decks
            # of tests/test_crossing_sheet_retune_1956.py: the 1.5 m / 28 MHz
            # one is `_deep_hub(28e6, 1.5, 2.5)`.)
            # Re-measured at the promotion to the nec5 executables (Rocketlake, T1,
            # MW_EXE_ARRAYS) through the nec5 executables, on a scan of the
            # same 16-radial hub written as a NEC-5 deck (`hub_nec` there:
            # 7-30 MHz, depth 0.15-3 m, radials and vertical 2.5-7.5 m), a
            # different geometry from `_deep_hub` (radials laid from the hub
            # out, the vertical and its 7th-of-15 feed counted from the base;
            # the worst case 30 MHz and 5 m, not 28 MHz and 2.5 m). The worst
            # measured: 1.93e-11 on
            # nec5-bs2 at 30 MHz, 1.5 m, 5 m (that module's
            # DECKS["deep_hub"], 1.40e-11 on nec5-razor2p there), and
            # 1.56e-11 on nec5-razor2p at 28 MHz, 0.5 m, 5 m; the sse2
            # builds the same on those two, and the launcher's own route on
            # DECKS["deep_hub"] the same digits (1.93e-11 / 1.40e-11).
            # The declared 6e-11 is NOT a measurement: it is margin, about 3x
            # over that measured worst case of 1.93e-11 (Steve, 2026-11-17;
            # 3e-11 before it, which left 1.6x). Still far under
            # DEFAULT_DRIFT_MAX, so no printout reads differently.
            drift=6e-11,
            offer=False,
        ),
        # Rotated copies snapped onto exact copies (momwire#2237): wires
        # that a rotation by 2*pi/N about a vertical axis of the deck maps
        # onto each other to within 2e-6 of the deck's extent -- a radial
        # field printed by EZNEC, at seven significant figures -- become N
        # exact copies at exactly 2*pi*s/N, before anything reads the
        # geometry (`_snap_congruent`). It CHANGES THE DECK, by its print
        # rounding: the answer is the structure's the deck describes, not the
        # rounded copy's. A set that does not map within the bar, a deck
        # already exact, and a snap that would change a junction or a ground
        # contact are left as written. Each copy's profile is the mean of
        # the N, also made mirror-symmetric where one vertical plane maps the
        # orbit onto itself (a radial's), so the keyed fill's mirror pairs
        # merge too. With `pair_reuse` (its keyed buried cross family,
        # momwire#2237 step 6) the keyed fill then merges as on a
        # full-precision deck; the two switches are independent. Python only, bs2 only: a geometry pre-pass in
        # the bs2 solver's constructor (the executables read the deck
        # themselves and do not run it). Not offered.
        Feature(
            name="snap_congruent",
            reach=1,
            env="MOMWIRE_X_SNAP_CONGRUENT",
            solvers=("bspline",),
            kind="python",
            issue=2237,
            since="2026-12-05",
            kwarg="snap_congruent",
            paths=(
                "src/momwire/_snap_congruent.py",
                "tests/test_snap_congruent_2237.py",
            ),
            label="snap rotated copies",
            summary=(
                "Treat radials that are rotated copies to within the deck's "
                "print precision as exact copies. Moves the deck by its "
                "rounding; with pair reuse over buried radials, a deck EZNEC wrote "
                "then solves as fast as one written to full precision."
            ),
            # |dZin|/|Zin|, snapped against the deck as written, the bs2
            # NEC-5 drop-in (Rocketlake, invented decks printed as EZNEC
            # prints them and to 6 decimals, scratch/2237-triple-memo step
            # 8): at most 6.5e-11 (32 sloped radials, 7 figures), 3.8e-11
            # with a C2 head, 1.2e-12 on momwire#2192's stub shape; 0 where
            # nothing snaps. Tiny against the moves (up to 4.4e-6 m) because
            # the snapped profile is the MEAN of the copies, and a
            # rotationally symmetric structure's Zin reads the copies only
            # through their mean to first order: what is left is second
            # order in the move. It does not bring the answer nearer a
            # full-precision deck's either (Zin stays its print rounding,
            # 3e-9 to 7e-8, away from it). A user's EZNEC-written buried deck
            # (117 wires, 64 of them snapped by at most 5.6e-7 m, a field
            # that is not one clean radial set: kept private; Haswell,
            # 2026-12-05) moved 1.0e-9, so the bound is 3e-9, ~3x that; a
            # deck rounded right at the 2e-6 bar would move more, still far
            # under DEFAULT_DRIFT_MAX.
            drift=3e-9,
            offer=False,
        ),
        # BSplineSolver's junction constraints eliminated before the factor
        # (momwire#1898): Z reduced to the constraint null space in place,
        # where the Schur route back-substitutes n_c extra right-hand sides.
        # The shipped fill and LAPACK, on a smaller system; the same
        # Galerkin solution up to rounding. A constraint matrix not of the
        # exact shape (+-1 entries, no column in two rows, no empty row)
        # takes the Schur route and says why ("schur: <reason>"), so no deck
        # is refused for it. The sector route reduces each harmonic's rows
        # (momwire#1983).
        #
        # Reach 9 (2026-11-28): every level bs2 runs on, the Python routes
        # and drop-ins (levels 1 to 5) and the nec5-bs2 and nec42-bs2
        # executables (6 to 9), whose `bspline::solve_ports` runs the same
        # reduction bit for bit (tests/test_kcl_nullspace_cxx_1898.py). Not
        # 10 or 11: those executables have no bs2 route.
        #
        # On by default since 2026-11-28 (Steve, on momwire#2187: "Lets make
        # this the default then"). The evidence, #2187's step 0 census
        # (Rocketlake, 4 threads, the NEC-5 drop-in, medians of 3): the
        # factor 2.6x faster on the junction-heavy decks (the W8IO whip
        # 82.9 -> 32.2 s, sym4 72.0 -> 27.9 s, hex6 75.1 -> 37.9 s; the
        # whip's 11,947 unknowns -> 9,918), and on the small and medium decks
        # (251 to 1,940 segments: a 10-element Yagi, a long wire, a 32-radial
        # vertical, the uniform-cores fan dipole, a buried hub) no measurable
        # cost and the same printed numbers. The drift bound below is 1e-11:
        # the whip measured 6.7e-13, but the Skylake nightly's sweep found
        # 5.28e-12 on a 48-radial screen (2026-11-30, below), so the first
        # bound, 1e-12, was too tight. Still five decades under
        # DEFAULT_DRIFT_MAX.
        # MOMWIRE_X_KCL_NULLSPACE=0, or the keyword False, is the Schur
        # route, bit for bit as before the promotion.
        Feature(
            name="kcl_nullspace",
            reach=9,
            env="MOMWIRE_X_KCL_NULLSPACE",
            solvers=("bspline",),
            kind="python",
            issue=1898,
            since="2026-11-11",
            kwarg="kcl_nullspace",
            paths=(
                "src/momwire/_kcl_nullspace.py",
                "tests/test_kcl_nullspace_1898.py",
                "tests/test_kcl_nullspace_cxx_1898.py",
                "tests/test_kcl_nullspace_sector_1983.py",
            ),
            label="eliminate junction constraints",
            summary=(
                "Solve nec5-bs2's and nec42-bs2's junction conservation "
                "by eliminating one wire end per junction before the factor, "
                "instead of carrying the constraints through the solve. Fewer "
                "unknowns and no extra solves on junction-dense designs (coils, "
                "cages, grids)."
            ),
            # Measured on the ELT whip (2,029 rows), nec5-bs2 degrees 1
            # and 2, free space and Sommerfeld: at most 6.7e-13. The Skylake
            # nightly's sweep (momwire#1837, night 2026-11-29): 152 cases
            # moved, every one back to its 11-28 Z bit for bit with
            # MOMWIRE_X_KCL_NULLSPACE=0; largest screen1131 radials=48 over
            # the fast ground 5.28e-12, the fan dipole over Sommerfeld
            # 1.84e-12, screen1131 radials=48 in free space 1.13e-12.
            drift=1e-11,
            offer=True,
            default=True,
        ),
        # The exact-kernel point moments as a k-series (Python and its C++
        # port): a new numerical path that flips last printed digits. The
        # executables' C++ route carries it too (`_exact_kernel_series_core`,
        # read from `ni_eval::Features`), but at reach 1 they have no
        # `EXE_FEATURES` row and refuse the variable by name.
        Feature(
            name="exact_kernel_series",
            reach=1,
            env="MOMWIRE_X_EXACT_KERNEL_SERIES",
            solvers=("razor",),
            kind="native",
            issue=1454,
            since="2026-10-13",
            aliases=("MOMWIRE_EXACT_KERNEL_SERIES",),
            # RazorSolver(exact_kernel_series=...); None defers to the
            # variable as read at import (`_exact_kernel_series.ENABLED`).
            kwarg="exact_kernel_series",
            # Not _exact_kernel_series.py: razor's flags-off plan reads its
            # constants and group_reach, so that module is stable code.
            paths=(
                "src/momwire/_accel_exact_kernel_series.cpp",
                "src/momwire/_exact_kernel_series_inline.h",
                "src/momwire/_exact_kernel_series_core.cpp",
                "src/momwire/_exact_kernel_series_core.h",
                "tests/test_exact_kernel_series_1454.py",
            ),
            label="exact kernel series",
            summary=(
                "Computes the exact-kernel point moments as a series in k. Flips "
                "last printed digits: at most 2.3e-14 of Zin as measured; the "
                "bound is conservative."
            ),
            # Measured on 105 synthetic razor2p dipoles (h/a 1.1 to 230; free
            # space, PEC and Sommerfeld ground; 54 of them at wavelengths just
            # inside the series' own bounds): |dZin|/|Zin| at most 2.3e-14.
            drift=1e-9,
            offer=False,
        ),
        # razor2p's solve in one C++ call from Python (the prototype, PR
        # #1479).
        Feature(
            name="razor_cxx",
            reach=1,
            env="MOMWIRE_X_RAZOR_CXX",
            solvers=("razor",),
            kind="native",
            issue=1479,
            since="2026-10-14",
            aliases=("MOMWIRE_RAZOR_CXX",),
            # Its C++ cores (_razor_solve_core, _razor_front_core) build the
            # razor2p executable too, so they are stable code; only the tests
            # of the opt-in route are its own.
            paths=(
                "tests/test_razor_cxx_front.py",
                "tests/test_razor_cxx_solve_proto.py",
            ),
            label="razor C++ solve",
            summary=(
                "Runs nec5-razor2p's whole solve in one C++ call from Python. A "
                "prototype. Not measured at Zin; the bound is conservative."
            ),
            drift=1e-6,
            offer=False,
        ),
        # razor2p's cross blocks across a frequency sweep from anchors
        # (`_razor_crossing_core.cpp`, `set_band_plan`): the above x below
        # blocks and the crossing node charges computed exactly at a few
        # wavenumbers spanning the sweep (Chebyshev-Lobatto, the plan's two
        # ends among them) and every other point's values interpolated
        # between them as they are (barycentric, no phase taken out: dividing
        # out exp(-j k R) measured worse). The above and below blocks stay
        # exact per frequency. The anchor count is chosen per deck from an
        # a-priori error bound (`anchors::bound`: the half band's phase turn
        # over the deck's above-to-below span, scaled by how fast k_m turns
        # with k), the fewest from 5 to 12 that meet a target a factor of
        # three under the drift below. Declines (the exact blocks, flag-off
        # bits) under too few frequencies, too wide a band, a deck too large
        # electrically for 12, a fill outside the plan or on another
        # geometry. One C++ core for the plan, the
        # entries and the interpolation (`_razor_crossing_core.h`'s
        # `anchors`): the nec5-razor2p executable's fill and RazorSolver's
        # (`_crossing_anchors_now`, which fills its anchors with its own
        # cross terms), so the two print the same bytes. It acts where a
        # seam hands the fill its sweep: the NEC-5 seam's stepping FR, in
        # C++ and in the drop-in. Reach 8: the Python routes and the nec5
        # executables (nec5-razor2p's alone, `EXE_FEATURE_BASES`).
        Feature(
            name="crossing_anchors",
            reach=8,
            env="MOMWIRE_X_CROSSING_ANCHORS",
            solvers=("razor",),
            kind="native",
            issue=2010,
            since="2026-11-17",
            kwarg="crossing_anchors",
            paths=("tests/test_crossing_anchors_1117.py",),
            label="shared ground-crossing entries across a sweep",
            summary=(
                "On a frequency sweep of a wire crossing the ground (a vertical "
                "over buried radials), compute the entries between the wires "
                "above and below the ground at a few frequencies and "
                "interpolate them at the rest, instead of computing them at "
                "every frequency."
            ),
            # |dZin|/|Zin| against off, full precision (the nec5-razor2p
            # executable's MW_EXE_ARRAYS, Rocketlake, the same threads both
            # sides), every point of a 21-point sweep, the anchor count the
            # error rule chose:
            #   the four-radial buried vertical (251 segments, 7 MHz, 3 %):
            #     5 anchors, 9.1e-12 at 1 thread, 9.9e-12 at 8;
            #   79 synthetic crossing decks (`_razor_crossing_core.cpp`'s
            #     calibration set, a held-out set and seven extremes: radials
            #     to 40 m at 28 MHz on sigma 1e-3, 1.5 m deep, sloped):
            #     5 to 12 anchors, worst 2.1e-9 (28 MHz, 6.3 m radials,
            #     sigma 1e-3, 9.5 %, 7 anchors).
            # A fixed five, the plan before the rule, reached 1.3e-5 on
            # those decks (12.7 m radials at 28 MHz, 9.5 %): the band alone
            # does not bound it. The rule's target is a third of this drift
            # and its estimate carries at least twice the calibration fit, so
            # the drift is the rule's bound with margin rather than a corpus
            # maximum. It is an a-priori estimate fitted on measurements, not
            # a proof: every stress point came in at most 0.46 of it, and the
            # worst measured anywhere is 24x under 5e-8. (Composed with the
            # opt-in crossing_table, retired in 0.110.0, momwire#1878, the
            # anchors interpolated the table's values, which are not smooth
            # in k: 2.0e-8 against the table alone, inside this drift.)
            drift=5e-8,
            offer=False,
        ),
        # The crossing fill's transmitted kernels from one table per fill
        # (`_crossing_cheb_inline.h`): the six kernels, their closed-form
        # singular part taken out and the above-ground ray divided out,
        # interpolated (Chebyshev, degree 4) on boxes sized by their distance
        # from the crossing node and by the soil's 1/|k_m|, every node the
        # column twin's; the corner zone (2 cm around a crossing node) and
        # anything outside the deck's extents the column twin itself. No
        # sheet census and no sheets. Two crossing fills read it:
        #   razor2p's cross blocks and crossing node charges, contracted
        #   directly (`_razor_crossing_core.cpp`'s `main_cheb` /
        #   `end_vectors_cheb`): no triple memo, every pair read and
        #   contracted at once, and a far source segment (6 or more of its
        #   lengths away) takes 3 Gauss nodes where the shipped rule grades;
        #   bs2's crossing serve (`_bspline_crossing_core.cpp`), whose memos
        #   take every fresh row from the table (`Memo::cheb`): its
        #   quadrature, its memo order and its contraction are the shipped
        #   serve's, only the kernel values move.
        # One C++ route per family for the executables and the Python solver,
        # which hands the C++ fill its matrix (`razor_crossing_cheb`,
        # `bspline_crossing_cheb`), so the two write the same bits. A fill
        # whose extents need more boxes than a table holds, or (Python) a
        # restricted fill or one the C++ route does not take as the fill's,
        # takes the shipped cross terms. Reach 9: every level whose engine
        # carries the route, the Python routes, the nec5 executables
        # (nec5-razor2p and nec5-bs2) and the nec42-bs2 executable. Not 10 or
        # 11: those executables are sinusoidal, which carries no route for it.
        #
        # Reach history. Reach 8 (2026-12-08), as crossing_anchors: the
        # Python routes and the nec5 executables; the nec42-bs2 executable
        # (level 9) refused it asked and ran without it by default, so on a
        # deck over the scope it gave the Python NEC-4.2 drop-in's answer
        # within `drift`, not its bytes -- the one exception to "fully
        # promoted before the flip" (Steve, 2026-12-26). Reach 9 (2026-12-27,
        # Steve: "3, start"; momwire#2513): certified on nec42-bs2 by a
        # certification build (MW_EXE_CERTIFY=crossing_cheb) asked on, held
        # to `momwire-nec42` under the time mask on the invented decks of
        # tests/data/crossing_cheb_1173 over the scope (hub3, hub8,
        # hub8_deep, hub8_one, rod2r_field): every byte but line 2's
        # certification stamp, the table built with the drop-in's own row
        # counts (table and column-twin rows equal, deck by deck). Since then
        # nec42-bs2 runs it by default, as the drop-in does, and leaves the
        # certification build.
        #
        # On by default since 2026-12-09 (Steve, "turn crossing_cheb on by
        # default with a size threshold"), within a SIZE SCOPE: a fill takes
        # the table only when its crossing is large enough to repay one --
        # the quadrature nodes on its above segments times those on its
        # below segments, at bs2's near knobs (`near_axis_size`), at least
        # `ni_eval::CROSSING_CHEB_MIN_NODE_PAIRS` (131,072), or those on
        # segments with an end on the plane, at least
        # `CROSSING_CHEB_MIN_PLANE_PAIRS` (4,096). Both bounds live in
        # _near_interface_eval.h, with the measurement that set them. Under
        # both the fill is the shipped one, bit for bit, whatever asked for
        # the feature. The measure is a count of the deck's own quadrature, so
        # Python and the executables (one C++ route) and every thread count
        # place a deck the same way.
        Feature(
            name="crossing_cheb",
            reach=9,
            env="MOMWIRE_X_CROSSING_CHEB",
            solvers=("bspline", "razor"),
            kind="native",
            issue=1173,
            since="2026-12-08",
            kwarg="crossing_cheb",
            paths=(
                "src/momwire/_crossing_cheb_inline.h",
                "tests/test_crossing_cheb_1173.py",
                "tests/test_crossing_cheb_bs2_1173.py",
            ),
            label="table for the entries across the ground",
            summary=(
                "On a deck with wires both above and below the ground (a vertical "
                "over buried radials), read the entries between them from one "
                "table per frequency and add them up directly, instead of "
                "computing each. On by default where the deck is large enough "
                "for the table to pay; much faster on large radial fields; the "
                "input impedance moves by about one part in a billion."
            ),
            # |dZin|/|Zin| against off, full precision (the nec5-razor2p
            # executable's MW_EXE_ARRAYS, Rocketlake avx2, 8 threads both
            # sides): every deck under tests/fixtures the table route took (50
            # decks, 54 runs), worst 2.4e-9 (buried_grazing_1672/deep_s40),
            # and invented radial fields of 16 to 64 radials, over 5 mS/m and
            # 0.5 S/m, with buried legs to 3 m, at 7 and 28 MHz: at most
            # 3.4e-10. Every built box sat within 8e-9 (key-scaled) of the
            # column twin at sampled interior points.
            drift=1e-8,
            offer=True,
            default=True,
        ),
        # NEC-2's free-end condition on the point-matched sinusoidal basis
        # (momwire#2033, Steve 2026-11-18): the current runs onto the end cap,
        # X = J1(ka)/J0(ka) in NEC Part I's Eqs. 23 and 54-64, where the
        # default takes it to zero. A compatibility option for comparing with
        # NEC-2 engines, not better physics (momwire#1327 kept no cap as the
        # default). Off by default and never seeded: `drift` is 1.0, no
        # bound, because it changes the answer on purpose. Offered (Steve,
        # 2026-11-19), so antennaknobs shows it as an unticked box wherever
        # it is certified (levels 1-3 of its reach: the hosted app, Linux sse2
        # and Windows installs; not macOS), labelled as changing the answer,
        # not faster, and never seeded on. momwire#2033 measured the end condition's effect at up to 58 % of Zin, stock nec2c
        # against this solver over 65 frequencies of a fat-wire log-periodic
        # Yagi.
        #
        # Verified against nec2c on the NEC-2 route only. The NEC-4.2 slot's
        # route honours it on a deck with no junction the NEC-4 rule solves,
        # with no reference compared there. A deck with such a junction and a
        # free end refuses, because that route has its own end cap and this
        # one could not act. A buried or crossing deck with a free end refuses
        # too.
        #
        # The NEC-2 drop-in launcher (`momwire-nec2c-sinusoidal`, or any
        # `momwire-nec2c*` running the sinusoidal basis) turns it ON by
        # default (Steve, 2026-11-19): that launcher exists to answer like
        # NEC-2. `default` here stays False, so the Python API, the NEC-4.2
        # slot, the NEC-5 drop-in and antennaknobs are unchanged. There
        # MOMWIRE_X_NEC2_END_CAP=0 gives the no-cap answer and =1 the
        # refusing one; unset, a deck the cap would refuse runs without it
        # and its printout says so (`_nec2_end_cap.launcher_default`).
        #
        # Reach 4, `dropin-linux-windows` (Steve, 2026-11-19), so that default
        # is certified on the route it runs on: certified on the drop-in on
        # the evidence of the nec2c agreement (the 71 nec_portal decks through
        # the launcher, =0 byte-identical to the uncapped printouts and the
        # default identical to =1; the synthetic decks above at nec2c's five
        # printed figures) and the W8IO whip and log-periodic Yagi (the
        # default's Z identical to =1, timing unchanged). Python-kind, so the
        # macOS drop-in (level 5) still runs it, uncertified.
        #
        # One executable carries it by NAMED EXCEPTION (Steve, 2026-11-20,
        # momwire#2065): the nec2c-sinusoidal executable (level 11) runs it as
        # its launcher's own default, as the Python launcher does, certified
        # by the same corpus gate run against that launcher (the 71 nec_portal
        # decks: 69 byte-identical with the cap at its default, =0 and =1, the
        # 2 GN 0 decks refused by name, 0 differing; tests/test_standalone_
        # nec2c.py). Reach stays 4: reach is one number, so raising it to 11
        # would certify levels 5..10 (the macOS drop-in among them) on no
        # evidence. :data:`EXE_LAUNCHER_DEFAULTS` records the exception.
        Feature(
            name="nec2_end_cap",
            reach=4,
            env="MOMWIRE_X_NEC2_END_CAP",
            solvers=("sinusoidal",),
            kind="python",
            issue=2033,
            since="2026-11-18",
            kwarg="nec2_end_cap",
            paths=(
                "src/momwire/_nec2_end_cap.py",
                "tests/test_nec2_end_cap_2033.py",
            ),
            label="NEC-2 free-end cap (changes the answer)",
            summary=(
                "Uses NEC-2's end condition at free wire ends, so the sinusoidal "
                "solver can be compared with NEC-2 engines. This deliberately "
                "changes the answer, most on fat wires, and is not a better "
                "model of a real wire end."
            ),
            drift=1.0,
            offer=True,
        ),
        # NEC-2's interaction approximation (`_nec2_far_approx`): a pair whose
        # segment centres are more than the range apart (1 wavelength, NEC-2's
        # default, or a deck's KH card, which the NEC-2 reader accepts only
        # with this on) takes the source segment's current lumped into a
        # dipole at its centre. APPROXIMATE, so never on by default anywhere:
        # it trades the answer's last digits for a cheaper fill
        # (`_sinusoidal_far_core.cpp`), and moves momwire-nec2c-sinusoidal
        # toward NEC-2 engines on the decks where they apply it. NEC-2
        # dialect only: the NEC-4 junction rule and buried or crossing wires
        # refuse. Native (a new C++ kernel), reach 1: certified on Linux avx2
        # Python only, so the drop-in route (level 4) refuses it.
        #
        # `drift` 1e-3, a declared bound above everything measured
        # (2026-11-20, Linux avx2, the port admittances on against off at
        # NEC-2's 1 wavelength): 1.3e-4 at most, on a 1049-segment raised
        # whip with radials over a Fresnel ground; 2e-5 to 9e-5 on the same
        # family at 1049-4387 segments in free space, over PEC and over
        # Sommerfeld; 5.4e-5 at most over the 71 nec_portal decks, 13 of
        # which have a pair beyond the range; 1.2e-6 on a 688-segment
        # log-periodic. OpenNEC's own approximation moved a 5,000-segment
        # whip's Z by 5.1e-4. On those decks, with the NEC-2 launcher's
        # settings, momwire then reads nec2c's five printed figures.
        #
        # Stage 1 of momwire#2082: the Python route at reach 1. Its follow-ups
        # (reach, the nec2c executable, the EK and folded speed-ups,
        # antennaknobs' importer) are listed there.
        Feature(
            name="nec2_far_approx",
            reach=1,
            env="MOMWIRE_X_NEC2_FAR_APPROX",
            solvers=("sinusoidal",),
            kind="native",
            issue=2082,
            since="2026-11-20",
            kwarg="nec2_far_approx",
            paths=(
                "src/momwire/_nec2_far_approx.py",
                "src/momwire/_sinusoidal_far_core.cpp",
                "src/momwire/_sinusoidal_far_core.h",
                "src/momwire/_accel_sinusoidal_far.cpp",
                "tests/test_nec2_far_approx.py",
            ),
            label="NEC-2 far-pair approximation",
            summary=(
                "Uses NEC-2's interaction approximation: segment pairs more "
                "than a wavelength apart (or a deck's KH range) are filled "
                "from a lumped current, as NEC-2 does. A faster fill on large "
                "decks, and closer to NEC-2 engines there, at the cost of the "
                "answer's last digits."
            ),
            drift=1e-3,
            offer=True,
        ),
        # The dense port solve by complex64 LU and complex128 iterative
        # refinement (momwire#2125): `_lapack.solve` / `solve_transposed` /
        # `factor_and_solve` under `mixed_lu_scope`, which each family sets
        # around its one-shot solve: sinusoidal (`compute_port_solution`, the
        # swept impedance), bs2 / bs1 (`_solve_with_kcl*`'s `_lu_solve` and
        # the KCL-reduced solve; hmatrix and arrayblock only on their dense
        # fallback), razor2p (its three `_lu_solve`s) and sg
        # (`_solve_constrained`). Sinusoidal's kept factor too
        # (`compute_impedance`'s Z_factors, the entry antennaknobs solves
        # through): `lu_factor_kept` keeps the complex64 LU beside the intact
        # Z (`_lapack.MixedLU`), and each later solve (the adjoint, another
        # right-hand side) refines from it until one falls back and factors Z
        # in place. Not the other kept factors (`lu_factor_strict`:
        # arrayblock's groups), the stacked swept solves, or the
        # rotational-symmetry sectors.
        # Shipped LAPACK and BLAS routines only (cgetrf, cgetrs, the complex128
        # residual product), so python-kind: on the drop-in it runs,
        # uncertified, and the NEC-2 launcher's nec2c-layout printout does
        # not name it. The refinement must reach a normwise backward error of
        # u64 (2**-53), or the floor of a complex128 residual under zcgesv's
        # sqrt(n) u64, after at least two corrections, contracting
        # by 2**-6 each sweep, within five; anything else -- no contraction,
        # the cap, an inf or NaN, a singular complex64 factor, a matrix whose
        # range complex64 cannot hold -- falls back to the ordinary complex128
        # factor on the untouched Z and returns the flag-off bits. Memory:
        # Z stays intact for the residuals, plus its complex64 copy, 1.5 Z
        # (the allowance with the flag on is 1.5 * 16 N^2 + 512 MB). No host
        # LAPACK route: the executables' table carries no cgetrf, so they
        # refuse the variable (no EXE_FEATURES row).
        #
        # `drift`, |dZin|/|Zin| flag on against off (Rocketlake, 2026-11-23,
        # 8 threads). Sinusoidal, the NEC-2 launcher route:
        #   W8IO ELT whip, n = 4392, 13 frequencies              2.5e-13
        #     (the same off at 4 threads against 8: 2.1e-13)
        # bs2 / bs1 / sg (momwire#2125 follow-up), the size rule forced off so
        # every solve is tried: the 71 nec_portal decks and every deck of
        # scripts/nightly/corpus.txt (nec4 dialect), 628 per engine:
        #   bs2 5.2e-13, bs1 2.1e-12, sg 7.1e-12 (a buried sg deck whose
        #   second complex128 factor itself moves Zin 1.1e-11; sg's worst
        #   such scatter is 2.4e-11)
        # razor2p, on the solution, through the NEC-5 drop-in: 4.9e-12.
        # Against an 80-bit reference (n <= 700, about 800 solves per engine)
        # the refined answer's worst error is no larger than the ordinary
        # route's: bs2 3.0e-12 (ordinary 3.1e-12), bs1 1.7e-12 (6.0e-12), sg
        # 2.6e-13 (5.5e-12), razor2p 1.1e-12 (1.1e-12). 2e-11 covers the
        # worst with 2.8x margin, far under DEFAULT_DRIFT_MAX.
        # Re-declared 1e-10 (Steve, 11-24) once antennaknobs reached the
        # mixed route on Sinusoidal's kept factor: the 10-element Yagi in free
        # space (beams.yagi, 8 directors; laptop, 8 threads) refines at every
        # rung with the gap growing as the mesh refines and Z's condition
        # with it (kappa_1 5.3e5 at n 2153; the mixed answer settles near
        # kappa u64, the ordinary one lower):
        #   n     1079     2153     4307     5931     7539     9329
        #   Zin   4.6e-12  9.2e-12  9.9e-12  2.0e-11  3.3e-11  1.9e-11
        # 3.3e-11 at worst, 3x under the bound. Re-measured 12-19 on
        # Rocketlake through antennaknobs' engine (its mesh has moved, so the
        # orders differ a little), every rung refined:
        #   n     1059     2113     4223     5811     7375     9141
        #   Zin   7.0e-12  1.7e-12  8.1e-12  2.6e-11  4.2e-11  2.6e-11
        # 4.2e-11 at worst, 2.4x under the bound. The bound is measured, not a
        # guarantee: a deck finer or worse conditioned than these may exceed
        # it, still far under LAST_DIGITS_DRIFT (a five-figure printout).
        # Large decks (n 2404 to 10442, bs2 / sg / razor2p / bs2 with
        # kcl_nullspace) print byte-identically bar timing and line 2.
        #
        # Speed (5 paired runs, medians, AVX-512 off; one frequency of the
        # NEC-5 whip): sinusoidal whip, 13 frequencies, 8 threads 1.19x, 1
        # thread 1.37x (with pair_reuse 1.23x / 1.54x); razor2p whip (n 6372)
        # 1.13x / 1.40x; bs2 whip with kcl_nullspace (n 10442) 1.15x / 1.42x;
        # a free-space bs2 array (n 4818) 1.05x / 1.28x; over Sommerfeld
        # ground (n 3614) and buried (n 2404), where the fill dominates,
        # 1.00x at 8 threads and 1.05x / 1.03x at one. The bs2 whip itself
        # declines: its Schur solve carries 2095 right-hand sides.
        # A stall fallback costs the complex64 factor and a sweep: 0.86x on
        # an over-segmented free-space pair (n 5204, kΔ 1e-3).
        # Peak RSS: sinusoidal whip 582 -> 737 MiB, razor2p whip 806 -> 1080
        # MiB, bs2 whip with kcl_nullspace 3252 -> 3635 MiB, each under its
        # 1.5 Z + 512 MB allowance.
        Feature(
            name="mixed_lu",
            reach=1,
            env="MOMWIRE_X_MIXED_LU",
            solvers=("bspline", "razor", "sinusoidal", "sinusoidal_galerkin"),
            kind="python",
            issue=2125,
            since="2026-11-23",
            kwarg="mixed_lu",
            paths=("tests/test_mixed_lu_2125.py",),
            label="mixed-precision solve",
            summary=(
                "Factors the moment matrix in single precision, about twice as "
                "fast, then refines the answer against the double-precision "
                "matrix until it is as accurate as the ordinary solve; any "
                "solve that does not converge cleanly is redone the ordinary "
                "way. Memory: the matrix plus a half-size copy."
            ),
            drift=1e-10,
            offer=True,
        ),
        # The sector (block-circulant) route for a deck that is N identical
        # sectors about one vertical axis (momwire#1029 bspline, #1897 off-
        # axis verticals, #1912 sinusoidal): one sector's rows filled, one
        # block solved per harmonic. Its keyword is older than this entry,
        # and keeps its contract: True refuses a deck the route does not
        # serve. The variable is the drop-ins' way in (Steve, 2026-11-24, on
        # momwire#1338: "Lets just do it for the dropin. We want it optin."):
        # with the keyword unset it TRIES the route and, on a deck or a
        # solver it does not serve, solves densely and says why
        # (`rotational_symmetry_declined`, the fill report's
        # `sector.declined`, a RotationalSymmetryDeclined warning). Never
        # auto-selected and off by default.
        #
        # bs2 / bs1, the point-matched sinusoidal solver and razor2p
        # (momwire#2323, `_razor_sector`) honour it. razor2p serves a deck
        # whose tents the rotation permutes: a hub's through-currents run from
        # its first listed end, so a hub listing its mast first; a hub
        # spelled from a sector wire is declined, naming momwire#1251. Not the
        # Galerkin subclass, whose keyword refuses by name.
        #
        # Reach 4, `dropin-linux-windows`, as pair_reuse: the drop-in on
        # Linux and Windows is the route asked for, and the levels above it
        # are every Python route but macOS. Python-kind (shipped fills and
        # LAPACK on one sector's rows), so the macOS drop-in (level 5) runs it
        # stamped uncertified. No executable carries it: there is no C++
        # sector route and no EXE_FEATURES row, so they refuse the variable.
        #
        # `drift`, |dZin|/|Zin| on against off through the drop-ins (laptop,
        # avx2, 2026-11-24; the port admittance at full precision), on
        # radial screens generated as each dialect writes them: a vertical on
        # the axis fed on the axis over N = 2 to 24 radials, flat or drooping,
        # rotated off the axes, free space, PEC and Sommerfeld (above the
        # ground, and buried through the portal and NEC-4.2), one to three
        # frequencies:
        #   NEC-5 bs2 / bs1, NEC-4.2 bs2, portal bs2 and sinusoidal, with
        #     N = 2-24 at 7-11 segments a wire: 1.4e-11 or less, except
        #     drooping and rotated N = 5 over Sommerfeld 2.3e-10 (sinusoidal)
        #     and N = 7 rotated 1.1 rad at 21-31 segments a wire 4.3e-10.
        #   The 80 EZNEC capture decks through NEC-5 bs2: 3 take the route
        #     (0013, 0033, 0034; 1.3e-12 at most), the other 77 decline and
        #     print the flag-off printout bar line 2.
        # The 4.3e-10 is the dense fill's own rounding, not the route: the
        # same deck solved densely moves 6.2e-10 when it is rotated 1.1 rad
        # about the axis. 1e-9, the route's own acceptance bar (its tests'
        # TOL), is 2.3x the worst; far under DEFAULT_DRIFT_MAX.
        #
        # The bar a deck is READ at is 1e-6 of its extent since 0.100.1
        # (Steve, 2026-12-01: hand-typed seven-digit decks miss by 2e-8 to
        # 8e-7 m). `drift` is unchanged and still means what it measured: a
        # deck that reads as N sectors at 1e-9 (`_rotational_symmetry.
        # EXACT_REL`), every deck above among them, is read exactly as before
        # and its Z is the same bits, unless the 1e-6 reading finds a multiple
        # of N (momwire#2340: radials about the origin typed at fixed
        # decimals are exactly 4-fold); that deck, like one between 1e-9 and
        # 1e-6, is solved at the higher order as below. A deck between 1e-9
        # and 1e-6 is solved
        # as its exactly symmetric idealisation (the mean of its N copies,
        # rotated) and says so (RotationalSymmetryIdealised, with the largest
        # move). The model is the MEAN of the copies, so for a drive on the
        # axis it differs from the deck at second order in the misses only
        # (the first-order change is one sensitivity times the sum of the N
        # back-rotated misses, which the mean zeroes). Measured (laptop,
        # avx2, 2026-12-01), a whip over N one-metre radials typed at seven
        # digits about an off-origin axis, bs2: largest move 1.9e-7 m (N = 8)
        # and 4.1e-7 m (N = 32); route against the typed deck solved densely
        # 2.1e-15 and 2.3e-14, inside `drift`. Neither bound is the route's
        # to promise for every deck, which is why it is said rather than
        # registered; the typed deck itself sits 1.9e-8 and 9.5e-9 from the
        # same screen at full precision.
        # razor2p (Rocketlake, avx2, 2026-12-10; scratch/2323-razor-sym, the
        # NEC-5 drop-in): invented buried screens of 2 to 32 radials, bare
        # and under a flat head, and elevated ones of 16 and 32, against the
        # dense solve: 3.6e-10 at most (3 radials, which bs2's route moves by
        # the same 3.6e-10), 1e-10 or less on every other deck.
        Feature(
            name="rotational_symmetry",
            reach=4,
            env="MOMWIRE_X_ROTATIONAL_SYMMETRY",
            solvers=("bspline", "razor", "sinusoidal"),
            kind="python",
            issue=1338,
            since="2026-11-24",
            kwarg="rotational_symmetry",
            paths=("tests/test_rotational_symmetry_dropin_1338.py",),
            label="rotational symmetry (radial screens)",
            summary=(
                "Solves a deck that is N identical sectors about one vertical "
                "axis (a vertical over a radial screen) from one sector's rows, "
                "one block per harmonic, instead of the whole matrix. A deck "
                "that is not built that way is solved as usual."
            ),
            drift=1e-9,
            offer=False,
            pragma=True,
        ),
        # The sector route for a deck that is only partly symmetric
        # (momwire#2238): a radial field under a flat head, a feed line or a
        # counterpoise off to one side, a far wire carrying a virtual source.
        # On, the route reads the deck three ways -- N rotated sectors (as
        # rotational_symmetry), the deck's group of rotations and vertical
        # mirrors (`_mirror_symmetry`), and a sub-structure split, the
        # C_N part solved by harmonics and the rest through a Schur complement
        # (`_substructure`) -- and takes the one whose fill is smallest, a
        # tie to the harmonic reading, then the split, then the mirror group
        # (`_rotational_symmetry.select`). The keyword
        # insists as rotational_symmetry's does; the variable tries, and a
        # deck no reading serves is solved densely and says why. Off, the
        # route is rotational_symmetry's alone, bit for bit; the readings are
        # chosen per solver (`_rotational_readings`), never process-wide.
        #
        # bs2 / bs1 take all three readings; the point-matched sinusoidal
        # solver and razor2p (momwire#2323) the rotation and the mirror group
        # (the split is bs2's alone). Reach 1, the hosted app: a new feature,
        # and offering it further is the maintainer's call. Python-kind, so a
        # drop-in runs it stamped uncertified; no executable carries it.
        #
        # `drift`: every served reading against the dense solve of the same
        # deck, |dZin|/|Zin| (Rocketlake, avx2, 2026-12-07;
        # scratch/2238-switch/agree.jsonl), on invented decks: free, PEC,
        # reflection-coefficient, Sommerfeld over and buried; N = 8, 16 and
        # 32; the headed, feed-line and far-wire variants, a mast and head
        # 1.5x the radials' radius, and the adversarial 1 mm moves:
        #   above the ground, every reading      2.4e-13 (sinusoidal 5.1e-13)
        #   buried, the split                    3.0e-11
        #   buried, the mirror group (mixed r)   1.1e-10
        # The buried figures are the dense fill's own ACA floor, not the
        # route: with it off (MOMWIRE_CROSSING_FORCE_DENSE=1) they are 8.9e-14
        # and 2.3e-13. On momwire's nec_portal corpus (71 decks, 27 served)
        # the port admittance moves 2.8e-12 (bs2) and 3.4e-11 (sinusoidal) at
        # most. razor2p (2026-12-10, scratch/2323-razor-sym): the harmonic
        # reading and the C2v group on the invented buried screens, 3.6e-10
        # at most (3 radials, as its rotational_symmetry). 1e-9 is the
        # route's own bar, as rotational_symmetry's.
        Feature(
            name="partial_rotational_symmetry",
            reach=1,
            env="MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY",
            solvers=("bspline", "razor", "sinusoidal"),
            kind="python",
            issue=2238,
            since="2026-12-07",
            kwarg="partial_rotational_symmetry",
            paths=(
                "src/momwire/_mirror_symmetry.py",
                "src/momwire/_substructure.py",
                "tests/test_partial_rotational_symmetry_2238.py",
            ),
            label="partial rotational symmetry (radials under a head)",
            summary=(
                "Solves a deck that is only partly symmetric, such as a radial "
                "field under a flat top or beside a feed line, from the rows of "
                "its symmetric part, instead of the whole matrix. A deck with no "
                "symmetric part is solved as usual."
            ),
            drift=1e-9,
            offer=False,
        ),
        # A C0 break in bs2's basis at a point port (momwire#2407): a source,
        # and since 2026-12-19 (Steve: "extend it to loads, TLs, and network
        # ends") named as what it always did on the centre-addressed paths,
        # where an LD 0/1/4 load and a TL / NT end are 0 V feeds of the solve.
        # The break moves only each port's own gap susceptance (Im Y_ii; Re Y
        # and Y_ij are unchanged to ~1e-8 in the limit), so it matters at a
        # high-impedance site: at x1, a trap 2.4e-2 -> 1.2e-2, a TL end at a
        # 3 kohm point 2.2e-1 -> 1.3e-2, an NT port there 1.2e-1 -> 1.7e-2;
        # at a 50 ohm load or a low-impedance TL / NT end it moves Zin
        # <= 1.5e-3, below what a ladder resolves (scratch/2407-sites/PLAN.md).
        # A port's neighbours do not decide its break (a 0 V card on the next
        # segment took it from the feed until 2027-01). A SPREAD LOAD is not
        # broken: a port that is only a load with an equal load within one
        # segment, as an LD over a range is read; no measured gain, three
        # times the unknowns (scratch/2407-neighbour/NOTES.md). LD 2 / 3 / 5
        # are materials, never ports.
        #
        # bs2's degree-2 spline is C1 along a wire, so a delta gap inside one wire
        # forces dI/ds continuous across the gap: on a symmetric drive the
        # charge at the feed is held at zero, where a real gap carries a
        # charge of each sign. On, a point feed on one of the wire's interior
        # knots gets that knot at multiplicity d, so the basis is C0 there and
        # its slope is free on each side: the space of the same wire spelled
        # as two wires meeting at the feed with a node gap. A point feed at a
        # segment's CENTRE (where every NEC-2/4 deck, and antennaknobs' odd
        # meshes, feed) has that segment solved as two of half its length with
        # the break between them; readouts stay on the caller's segments. Off
        # is the flag-off route, bit for bit. A feed neither on a knot nor on a
        # centre is solved as off with a FeedBreakDeclined warning; the break
        # never acts on the segment or smoothed feed models, or at degree 1
        # (already C0, so bs1 is `inert` and line 2 does not name it there).
        # The guard (`FEED_BREAK_MIN_H_OVER_A`, a break between segments
        # under 4 radii) holds only where the exact ring kernel does not run
        # on the deck as broken (2026-12-23): with the kernel a ladder past
        # it continues its curve, without it the reduced kernel's excess on
        # the break's segments grows. "auto" asks a break's segments for its
        # gap estimate only under 20 radii above ground
        # (`EXACT_KERNEL_AUTO_BREAK_H_OVER_A`, 2026-12-23; buried ones always):
        # above it the kernel's move at a break is a tenth or less of the
        # rung's own mesh error, so an ordinary mesh keeps the sector route
        # and the reduced-kernel cost. Line 2 names the feature only where a
        # solve broke the basis (`stamp_acted`): a declined break and
        # the NEC-5 seam's knot feeds print the off printout, line 2 included (tests/test_feed_break_guard_kernel_2407.py).
        # Steps 2 and 3a of the promotion path (every route gives the dense
        # broken answer): the H-matrix and array-block routes carry the break
        # (they fill the same basis; the array-block operator cache keys it,
        # and a partly fed array's two element shapes leave the lattice FFT);
        # the sector route carries it where each break's image under the
        # reading taken is a break (a feed on the mast; a load on every
        # radial, which the harmonic reading's port rule already demands),
        # since every reading pairs a wire's bases with its image's in order,
        # and steps aside to the dense solve, keyword or variable, where one
        # is not (a lone loaded radial under the split, a lone loaded head
        # wire under a mirror group) or where the symmetric idealisation
        # moves a break off its knot or centre; `port_sites` serves the broken
        # basis with a moving port that carries no break of its own
        # (tests/test_feed_break_routes_2407.py).
        #
        # It CORRECTS an unconverged term rather than approximating one. On a
        # 10 m dipole at 14 MHz against licensed NEC-5's limit in R, the off
        # error is order ~0.8 in N at both parities (+8.2e-3 even, +4.4e-3 odd
        # at 10 a half); on, -4.8e-4 and -6.1e-4, and it matches the fair
        # two-wire spelling (n + n, or n + h/2 + h/2 + n) to 1e-10. The same
        # holds over radius 0.1 to 5 mm, 3.5 and 28 MHz, and a Sommerfeld
        # ground. It is NOT a fix where bs2's node gap itself goes wrong: at a
        # segment only ~3 radii long in a dielectric (a 0.5 m dipole buried at
        # 300 MHz, refined to 321) bs2's reduced kernel adds an excess on the
        # node gap's own segments, and on inherits it; halving the fed segment
        # gets there a doubling sooner. No gap-fed engine converges in R there
        # (licensed NEC-5 included; momwire#2418), so compare G
        # (docs/2026-12-17-bs2-feed-break-2407.md).
        #
        # `drift`, |dZin|/|Zin| on against off (Rocketlake, avx2, 2026-12-17):
        #   invented half-wave dipoles, inverted Vs, a yagi, an off-centre-fed
        #     dipole at 10 a half, knot fed              4.5e-3 to 6e-3
        #   the same at odd counts, centre fed           2.9e-3 to 5e-3
        #   a delta loop fed mid-side                    1.2e-2 (7.2e-3 odd)
        #   a 10 m dipole at 28 MHz (near a full wave)   6.5e-1 at 10 a half
        #   a quarter-wave dipole tuned by a coil        4.5e-1 (2.4e-1 odd)
        #   the stable corpus: 33 of its NEC-4.2-dialect bs2 rows move,
        #     1.3e-3 to 1.8e-1, and 5.8e-1 on the buried dipole above
        # 0.7 bounds them. The NEC-5 corpus moves 0 of 108: its seam already
        # cuts a wire at a knot feed into a node gap (this feature's basis).
        #
        # Reach history. Reach 1 (2026-12-17), the hosted app, the lowest a
        # new feature takes. Reach 9 (2026-12-21, Steve: promote everywhere;
        # momwire#2407): every level bs2 runs on, the Python routes and
        # drop-ins (levels 1 to 5) and the nec5-bs2 and nec42-bs2
        # executables (6 to 9), as kcl_nullspace's reach 9. Not 10 or 11:
        # those executables have no bs2 route. Still off by default;
        # default-on is its own, later PR. Python-kind: a basis built from the
        # shipped kernels.
        #
        # The executables' C++ route carries it (momwire#2407 follow-up): bs2's
        # front (`BSplineSeamEngine::build`, `_bspline_front_core.cpp`, both
        # dialects, so nec5-bs2 and nec42-bs2) halves a fed segment centre,
        # raises the break knot to multiplicity d, and reads back on the
        # caller's mesh (`spline_readout`), as `BSplineSolver` does. It is
        # requested through the C++ feature set (`ni_eval::Features::
        # feed_break`), and the in-process hook `bspline_nec4_printout(features=
        # ["feed_break"])` holds that route to the Python slot byte for byte,
        # arrays to the bit, in every lane (tests/test_feed_break_cxx_2407.py).
        # Its EXE_FEATURES row (reach 9, off by default) lets nec5-bs2 and
        # nec42-bs2 run MOMWIRE_X_FEED_BREAK=1 as their launchers do, line 2
        # naming `+feed_break` where it acts, with no "uncertified" note
        # (`served::line2_marker`); nec5-razor2p
        # takes the variable and ignores it (EXE_IGNORED), as Python's razor2p
        # does; nec42-sinusoidal and nec2c-sinusoidal (levels 10, 11) refuse
        # it on. tests/test_standalone_nopython.py (nec5-bs2 and nec5-razor2p,
        # Linux, Windows, macOS) and tests/test_standalone_nec42.py
        # (nec42-bs2) hold each executable to its launcher. On the NEC-5
        # dialect it never acts: the seam already cuts a knot feed into a node
        # gap, so nothing moves, line 2 included.
        Feature(
            name="feed_break",
            reach=9,
            env="MOMWIRE_X_FEED_BREAK",
            solvers=("bspline",),
            kind="python",
            issue=2407,
            since="2026-12-17",
            kwarg="feed_break",
            paths=(
                "tests/test_feed_break_2407.py",
                "tests/test_feed_break_cxx_2407.py",
                "tests/test_feed_break_sites_2407.py",
                "tests/test_feed_break_routes_2407.py",
                "tests/data/feed_break_2407/*",
            ),
            label="bs2: C0 basis at feeds, loads and ports",
            summary=(
                "Lets bs2's current bend at a point feed, a lumped load or a "
                "TL / NT end, as a real gap's charge does, instead of holding "
                "it smooth there. Such a point at a segment's centre has that "
                "segment solved as two halves. The answer moves toward the "
                "converged one, most at a high-impedance point such as a trap "
                "or a full-wave feed; it is not an approximation. A load over "
                "a range of segments, and a distributed load, are left smooth. "
                "Segments only a few radii long, in a buried wire above all, "
                "are not helped."
            ),
            drift=0.7,
            offer=True,
            corrects=2407,
            inert=("bs1",),
            stamp_acted=True,
        ),
        # A point port that stands for a gap of a stated width, in wire radii
        # (`feed_gap_radii`, 2 unless given), at every mesh (momwire#2407,
        # #2496; `_feed_gap` has the derivation). A point port's own width is
        # the mesh's: with `feed_break`, 12 radii at h/a 1140 and 0.17 at 2.3,
        # so on segments under about 8 radii the break is narrower than any
        # real gap and its answer worse than the smooth one. This takes the
        # mesh's gap capacitance out and puts the stated width's in, by one
        # formula from the tube's static ring kernel and the basis, with no
        # constant fitted and no h/a threshold. Z and the port currents move;
        # the current along the wire, per volt at the ports, does not. It
        # turns `feed_break` on where that is asked neither way.
        #
        # Python only (reach 1): the executables' C++ has no twin yet.
        Feature(
            name="feed_gap",
            reach=1,
            env="MOMWIRE_X_FEED_GAP",
            solvers=("bspline",),
            kind="python",
            issue=2407,
            since="2027-01-01",
            kwarg="feed_gap",
            paths=("src/momwire/_feed_gap.py", "tests/test_feed_gap_2407.py"),
            label="bs2: a feed gap of stated width",
            summary=(
                "Makes every point feed, lumped load and TL / NT end on bs2 "
                "stand for a gap of one stated width, two wire radii unless "
                "given, whatever the mesh. Without it the gap's width follows "
                "the segment length, so a thick-wire or high-impedance feed "
                "drifts as the mesh is refined. Not an approximation."
            ),
            # The off route's error against a drawn 2-radius gap, as
            # `feed_break`'s drift is the off route's.
            drift=0.8,
            offer=True,
            corrects=2407,
            inert=("bs1",),
            stamp_acted=True,
        ),
        # razor2p's exact ring kernel on the near NON-coaxial pairs, the bent
        # neighbour (momwire#2494, `_bend_exact_kernel`): an observer near a
        # source's axis and ends takes the ring kernel at NEC-2 Theory Manual
        # p. 30's surface point, rho' = sqrt(rho^2 + a0^2) (a0 the observer's
        # radius), instead of the extended-kernel series evaluated at R ~ a.
        # Its rho -> 0 limit is the coaxial correction's kernel, so Z is
        # continuous through a bend angle of zero, where the off route jumps
        # (3.8e-5 of Zin at h/a 2; on, 5.9e-7). The region blends: weight 1
        # inside a radius of the axis, C1 to 0 by two, the radius shrinking
        # as (4a/gap)^2 past four radii and the pair dropped at sixteen
        # (`region_weight`: a hard edge at rho = a would be a 9 to 24 % jump
        # in the pair's kernel). It acts where the coaxial exact-kernel
        # correction acts, each buried medium's own fill included on
        # razor2p (the below one at Re(k_m) under eps_m), and steps aside,
        # named, elsewhere (a pair spanning the air/soil interface, bs2's
        # buried decks, the sector route, exact_kernel off, which "auto" is
        # on a deck with no segment under 3a). Python-kind, its pair moments
        # in C++
        # (`_accel_bend_exact_kernel.cpp`, the point TU's inline text; the
        # numpy reference where unbuilt): the module's C++ front and
        # prototype routes decline it to the Python route. The executables
        # carry both halves, bs2's solve on the two bs2 executables
        # (`_bend_bs2_core.h`) and razor2p's front fill on nec5-razor2p
        # (`_razor_bend_core.h`, the same pair loop, Python's bytes on the
        # seam gate), its buried fill included, medium by medium
        # (`_razor_buried_core.cpp`, held to the launcher on the buried
        # decks of tests/test_razor_bend_exact_kernel_exe_2494.py). Its
        # EXE_FEATURES row (reach 9, on by default) has
        # nec5-bs2, nec42-bs2 and nec5-razor2p run it as their launchers do,
        # unless MOMWIRE_X_BEND_EXACT_KERNEL is set off; line 2 names it in
        # neither case (`default_requested` seeds the C++ routes). Both
        # families honour it, so no executable ignores it. nec42-sinusoidal
        # and nec2c-sinusoidal (levels 10, 11) refuse it on and withdraw the
        # default: past its reach, and the sinusoidal family does not honour
        # it.
        # tests/test_standalone_nopython.py (nec5-bs2 and nec5-razor2p,
        # Linux, Windows, macOS) and tests/test_standalone_nec42.py
        # (nec42-bs2) hold each executable to its launcher.
        #
        # A correction (Steve 12-23: "a modification to the kernels for
        # faceted abutments"; 12-24: start the build). |dZin|/|Zin| against
        # NEC-5 (licensed, a black box) on invented decks
        # (tests/data/bend_exact_kernel_2494), off -> on, Rocketlake:
        #   GA loop N 36/108/324 (h/a 2.8 .. 0.31): .074/.536/1.107 % ->
        #     .083/.046/.042 %
        #   n10 helix, 1 cm wire, m 1/9/27: .045/3.00/5.72 % -> .018/.100/.070 %
        #   open 270-degree arc N 100/300/600: 1.67/7.15/3.01 % -> .19/.18/.14 %
        #   rounded L N 20/60/180: 1.27/4.18/3.18 % -> .044/.045/.077 %
        #   GA loop R 0.25 N 180/540/1080: .133/.259/.373 % -> .017/.017/.018 %
        # with the straight-dipole ladder bit for bit and the 12-gon ladder no
        # worse. Every target is under 0.2 %. So `drift` is the off route's
        # worst measured error, with margin: past DEFAULT_DRIFT_MAX by
        # design, never a seed.
        #
        # The default-flip census (2026-12-27, Rocketlake) measured more. The
        # release executables of main and of the flip, unset, on the 1186
        # decks under tests/fixtures and tests/data: 72 move on nec5-bs2 and
        # nec5-razor2p (avx2 and sse2 alike), 54 on nec42-bs2 (its slot
        # refuses the GA-360 loops), every one with bent fat pairs. The
        # largest |dZin|/|Zin|, on against off: razor2p 0.401
        # (bs2_bend_exact_kernel_2497/D_a0.01_n432, the 90-degree V) and
        # 0.175 (D_a0.01_n144); bs2 0.256 on nec42-bs2 (arc_600), 0.146 on
        # nec5-bs2 (arc_100), up to 0.21 on the fat GH fixtures of
        # nec2_ga_gh_1651. On against off stands in for the off route's
        # error because on is within 0.2 % of NEC-5 on the feature's own
        # ladders. The worked case, D_a0.01_n432 on razor2p: off 59.4 +
        # 9.0j is ~43 % from NEC-5's 55.8 - 15.7j, on 56.5 - 14.9j ~2 %.
        # Hence `drift` 0.45 (razor2p's 0.401 with margin) and the bspline
        # row's 0.3 (0.256 with margin); before the census both read 8e-2,
        # from razor2p's targets alone (the arc, 7.15 %).
        #
        # Promoted through all the levels first (Steve 12-25), then the
        # default flipped once (Steve 12-26: only once its reach covers every
        # level whose engine carries the route, the executables included).
        #
        # Reach history. Reach 1 (2026-12-24), the hosted app. Reach 5
        # (2026-12-26, momwire#2494): every Python and drop-in level, Linux
        # avx2 and sse2, Windows, the drop-in on Linux and Windows (all three
        # dialects), macOS. Not 6 on: the executables carried no route for it yet.
        # Certified by: the feature's suites in the Linux lane (level 1) and
        # test-macos (5); the same suites run on Rocketlake with
        # MOMWIRE_FORCE_VARIANT=sse2 (2: 128 passed; the Skylake nightly's
        # sse2 cells run the corpus at the defaults, so not the feature);
        # scripts/smoke_wheel.py's bend check on the Windows and macOS wheels
        # (3, 5: C++ against the numpy reference, pairs taken, Zin moved
        # within the drift); scripts/eznec_freeze/smoke.py's gate 16 on the
        # avx2 and win7 bundles (4: each NEC-5 launcher and NEC-4.2's bs2
        # answer a bent fat deck as the module does under the variable).
        # Reach 9 (2026-12-26, momwire#2494): every level its routes run on,
        # the executables included, once both halves were carried into them
        # (#2514: bs2 on nec5-bs2 and nec42-bs2; #2515: razor2p on
        # nec5-razor2p) and held to their launchers by a certification build.
        # Levels 6 to 9: nec5-bs2 and nec5-razor2p on Windows (MSVC, MinGW),
        # Linux and macOS, and nec42-bs2. Not 10 or 11: those executables are
        # sinusoidal, which carries no route for it. The executables leave
        # the certification build (MW_EXE_CERTIFY) with this reach.
        #
        # On by default since 2026-12-27 (Steve: "2, default"), with reach 9
        # covering every level whose engine carries the route. The bent fat
        # decks above are its evidence; a deck with no near non-coaxial fat
        # pair is unchanged bit for bit, since nothing is planned there.
        # MOMWIRE_X_BEND_EXACT_KERNEL=0, or the keyword False, is the route
        # before it, bit for bit. Still a correction (`corrects`): never a
        # seed and never a pragma.
        #
        # The promotion record. razor2p (PR #2495): ga_324 72.319 against
        # NEC-5's 72.364, arc_600 333.41 against 332.58. bs2 (PR #2500): loop
        # B, a = 1 cm, Aitken 0.004 % where off is 13-17 % off; the tapered
        # helix's -1.97j goes to 0.02j. Known costs: the first fill, up to
        # 1.28x (bs2, N 972) and 1.22x (razor2p, ga_324); razor2p's C++ front
        # route declines where the deck has bent pairs; bs2 decks fed at a
        # corner or on segment 1 are slightly worse (the seam's segment-1
        # feed, momwire#2496).
        #
        # BendExactKernelDeclined warns only where there is something to lose,
        # bent fat pairs a route does not correct (antennaknobs passes every
        # served keyword, AK#2317); elsewhere stepping aside is silent. Since
        # the default flip it warns only when asked for (the keyword True or
        # the variable on): on by its default, a route stepping aside is
        # silent, as a declined default-on feature is elsewhere.
        Feature(
            name="bend_exact_kernel",
            reach=9,
            env="MOMWIRE_X_BEND_EXACT_KERNEL",
            solvers=("razor", "bspline"),
            kind="python",
            issue=2494,
            since="2026-12-24",
            kwarg="bend_exact_kernel",
            paths=(
                "src/momwire/_bend_exact_kernel.py",
                "src/momwire/_accel_bend_exact_kernel.cpp",
                "tests/test_bend_exact_kernel_2494.py",
                "tests/test_bend_exact_kernel_edge_2494.py",
                "tests/test_bend_exact_kernel_routes_2494.py",
                "tests/data/bend_exact_kernel_2494/*",
                "src/momwire/_bend_exact_kernel_inline.h",
                "src/momwire/_razor_bend_core.*",
                "tests/test_razor_bend_exact_kernel_exe_2494.py",
                "tests/data/razor_bend_exact_kernel_exe_2494/*",
                "tests/test_razor_bend_exact_kernel_buried_2494.py",
                "tests/data/razor_bend_exact_kernel_buried_2494/*",
                "src/momwire/_bend_exact_kernel_bs2.py",
                "src/momwire/_accel_bend_bs2.cpp",
                "tests/test_bs2_bend_exact_kernel_2497.py",
                "tests/test_bs2_bend_exact_kernel_routes_2497.py",
                "tests/test_bs2_bend_reciprocity_2503.py",
                "tests/data/bs2_bend_exact_kernel_2497/*",
            ),
            label="exact kernel at bends",
            summary=(
                "Gives segment pairs that meet at a bend, where one segment's "
                "centre sits inside its fat neighbour, the exact kernel of the "
                "wire's surface instead of the thin-wire series, as straight "
                "neighbours already get (razor2p and bs2). Moves the answer "
                "toward the converged one on curved wire meshed in short "
                "segments (loops, arcs, helices of thick wire); a straight wire "
                "is unchanged. It acts where the exact kernel does. On by "
                "default; turning it off gives the older answer."
            ),
            drift=0.45,
            offer=True,
            default=True,
            corrects=2494,
            families=(
                # bspline (momwire#2497): the same kernel, region and pair
                # search, through bs2's Galerkin moments
                # (`_bend_exact_kernel_bs2`). Python, at the feature's reach
                # (9) as razor2p's row: the Python routes and drop-ins and
                # the two bs2 executables, whose C++ solve carries it
                # (`_bend_bs2_core.h`). Drift: see the comment above the
                # entry.
                FamilyReach("bspline", reach=9, kind="python", drift=0.3),
            ),
        ),
    )
}


# Which route this code is running under: "python" unless a drop-in entry
# (`momwire.dropin.nec5._shell.render`, `momwire.dropin.nec2c`'s `render_deck`)
# set "dropin" around its deck. Read by `check` and `stamp` when no context is
# passed.
_CONTEXT: contextvars.ContextVar[str] = contextvars.ContextVar(
    "momwire_feature_context", default="python"
)


@contextlib.contextmanager
def context_scope(context: str):
    """Run the body as `context` (``"python"`` or ``"dropin"``)."""
    token = _CONTEXT.set(context)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def in_context(context: str):
    """Decorate an entry point so its body runs as `context`."""

    def wrap(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with context_scope(context):
                return fn(*args, **kwargs)

        return wrapper

    return wrap


class FeatureNotCertified(RuntimeError):
    """A native feature was asked for outside its reach."""


# --- per-deck pragmas --------------------------------------------------------
#
# A deck may turn on a `pragma` feature for itself in a comment card, one
# feature a line:
#
#     CM momwire: pair_reuse
#
# The card is CM (either case) after any blanks or tabs; its text, after
# blanks or tabs, starts with "momwire:" (any case), and the name is the run
# of ASCII letters, digits and underscores after it (blanks or tabs between),
# lowered; the rest of the line is ignored. Lines end at CR or LF. EZNEC
# writes only the model's title as a CM card (under 30 characters, and the
# model's name), so its users set the variable instead (portal-usage.md;
# Steve, 2026-11-30). The deck readers never see this:
# a pragma card is an ordinary comment, echoed as before.
#
# A pragma acts as the feature's VARIABLE would for that deck, never as its
# keyword True: the variable set either way wins (MOMWIRE_X_<NAME>=0 is the
# user's kill switch), and a route that cannot serve the deck declines as it
# does under the variable. A name that is not a pragma feature here (unknown,
# not marked `pragma`, or one this process withholds, `withhold_pragmas`) is
# ignored and named on line 2 (`pragma_note`). The executables' copy of the
# reader and the rule is `deck_pragmas` in standalone/momwire_razor2p.cpp;
# tests/test_deck_pragma.py holds the two to one table.

PRAGMA_PREFIX = "momwire:"
_PRAGMA_BLANKS = " \t"
_PRAGMA_NAME_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)


def deck_pragmas(text: str) -> list[str]:
    """The feature names `text`'s ``CM momwire: <name>`` cards ask for, in
    the order they first appear, each once. Not checked against the
    registry (:func:`pragma_scope` sorts them)."""
    names: list[str] = []
    for line in text.replace("\r", "\n").split("\n"):
        card = line.lstrip(_PRAGMA_BLANKS)
        if card[:2].upper() != "CM":
            continue
        rest = card[2:].lstrip(_PRAGMA_BLANKS)
        if rest[: len(PRAGMA_PREFIX)].lower() != PRAGMA_PREFIX:
            continue
        rest = rest[len(PRAGMA_PREFIX) :].lstrip(_PRAGMA_BLANKS)
        end = 0
        while end < len(rest) and rest[end] in _PRAGMA_NAME_CHARS:
            end += 1
        name = rest[:end].lower()
        if name and name not in names:
            names.append(name)
    return names


# The pragma features this process never takes from a deck: set by an
# executable's embedded launcher (standalone/momwire_razor2p.cpp's fallback)
# to the ones the executable does not carry, so its Python answer ignores
# them as the C++ route does.
_PRAGMA_WITHHELD: frozenset[str] = frozenset()


def withhold_pragmas(names) -> None:
    """Ignore a pragma for each of `names` from now on in this process."""
    global _PRAGMA_WITHHELD
    _PRAGMA_WITHHELD = frozenset(names)


def pragma_eligible(name: str) -> bool:
    """Whether a deck's pragma may turn `name` on here."""
    feature = FEATURES.get(name)
    return (
        feature is not None
        and feature.pragma
        and feature.drift <= DEFAULT_DRIFT_MAX
        and not feature.default
        and name not in _PRAGMA_WITHHELD
    )


# (the pragma features on, the names ignored, the overridden variables as
# "VAR=value") for the deck being answered, or None outside a deck's scope.
_PRAGMAS: contextvars.ContextVar[
    tuple[frozenset[str], tuple[str, ...], tuple[str, ...]] | None
] = contextvars.ContextVar("momwire_feature_pragmas", default=None)


def _pragma_overridden(names) -> tuple[str, ...]:
    """The card's eligible features whose variable is set to a value that
    does not turn them on, each as ``VAR=value`` (momwire#2200): the
    variable decides, so the card did nothing and line 2 says so. The
    variable is the one :func:`_env_value` reads (the feature's own, then
    its older spellings), the value as set but for its whitespace."""
    out = []
    for name in names:
        feature = FEATURES[name]
        for var in (feature.env, *feature.aliases):
            value = _set(var)
            if value is not None:
                if value.lower() not in _ON:
                    out.append(f"{var}={'_'.join(value.split())}")
                break
    return tuple(out)


@contextlib.contextmanager
def pragma_scope(text: str):
    """Answer one deck under its own pragmas (:func:`deck_pragmas`): each
    eligible one reads as its variable set on (:func:`_env_value`) unless
    the variable is set; the rest are named by :func:`pragma_note`. A scope
    inside another is the outer one's (a chain's structures share their
    file's), and a deck with no pragma card changes nothing."""
    if _PRAGMAS.get() is not None:
        yield
        return
    names = deck_pragmas(text)
    on = frozenset(n for n in names if pragma_eligible(n))
    ignored = tuple(n for n in names if n not in on)
    token = _PRAGMAS.set((on, ignored, _pragma_overridden(n for n in names if n in on)))
    try:
        yield
    finally:
        _PRAGMAS.reset(token)


def pragma_scoped(fn):
    """Decorate a drop-in entry whose first argument is the deck's text so
    its body runs under :func:`pragma_scope`."""

    @functools.wraps(fn)
    def wrapper(text, *args, **kwargs):
        with pragma_scope(text):
            return fn(text, *args, **kwargs)

    return wrapper


def pragmas_on() -> frozenset[str]:
    """The pragma features the deck being answered turns on (before the
    variables, which win), or none."""
    scope = _PRAGMAS.get()
    return frozenset() if scope is None else scope[0]


def pragma_note() -> str:
    """Line 2's note for the deck's pragmas that did nothing: ``""`` when
    there are none, else ``"(pragma ignored: a, b)"`` for the names this
    route does not take, then ``"(pragma overridden: VAR=0)"`` for the ones
    whose variable is set to a value that is not on (momwire#2200), joined
    by a space when both."""
    scope = _PRAGMAS.get()
    if scope is None:
        return ""
    notes = []
    if scope[1]:
        notes.append(f"(pragma ignored: {', '.join(scope[1])})")
    if scope[2]:
        notes.append(f"(pragma overridden: {', '.join(scope[2])})")
    return " ".join(notes)


def _set(var: str) -> str | None:
    value = os.environ.get(var)
    return value.strip() if value is not None and value.strip() else None


def _warn_removed_env() -> None:
    """Once per process, say of each removed variable that is set that it is
    ignored (:data:`REMOVED_ENV`), and of each retired feature's variable
    that asks for its deleted path that it is (:data:`RETIRED`)."""
    global _removed_env_warned
    if _removed_env_warned:
        return
    _removed_env_warned = True
    for var in REMOVED_ENV:
        if _set(var) is not None:
            warnings.warn(removed_env_note(var), FutureWarning, stacklevel=4)
    for note in take_retired_env_notes():
        warnings.warn(note, FutureWarning, stacklevel=4)


def _env_value(feature: Feature) -> bool | None:
    """What the environment says of `feature`: True (on), False (set to
    anything else, "0" say) or None (unset or empty: the default).

    The feature's own variable first, then its older spellings
    (``aliases``). Unset, a pragma of the deck
    being answered (:func:`pragma_scope`) reads as on."""
    _warn_removed_env()
    for var in (feature.env, *feature.aliases):
        value = _set(var)
        if value is not None:
            return value.lower() in _ON
    if feature.name in pragmas_on():
        return True
    return None


def requested(name: str, kwarg_value: object = None) -> bool | None:
    """What was asked of `name`: the keyword's value when one was passed (not
    None), else its variable's (:func:`_env_value`), else None, when nothing
    asked and the default decides. A route with a default of its own (the
    NEC-2 launcher's `nec2_end_cap`) reads this to apply it only then. A
    retired feature (:data:`RETIRED`) answers None the same way when nothing
    asked (keyword None, variable unset), else what every caller gets."""
    if name in RETIRED:
        _warn_removed_env()
        if kwarg_value is None and _set(RETIRED[name].env) is None:
            return None
        return _note_retired(name, kwarg_value)
    if kwarg_value is not None:
        return bool(kwarg_value)
    return _env_value(FEATURES[name])


def _env_on(feature: Feature) -> bool:
    return _env_value(feature) is True


def default_on(name: str, context: str | None = None) -> bool:
    """Whether `name` is on when nothing asks either way: a default-on
    feature where it is certified (`context` defaulting to the running
    one), else no. A retired one: what every caller gets."""
    if name in RETIRED:
        return RETIRED[name].answer
    feature = FEATURES[name]
    if not feature.default:
        return False
    return certified(name, _CONTEXT.get() if context is None else context)


def family(name: str, solver: str | None) -> FamilyReach | None:
    """Feature `name`'s row for solver family `solver` (``families``), or
    None when it has none (the feature's own reach, kind and drift apply).
    A retired feature has none."""
    if name in RETIRED:
        return None
    for fam in FEATURES[name].families:
        if fam.solver == solver:
            return fam
    return None


def _decide(
    name: str,
    kwarg_value: object,
    solver: str | None,
    context: str | None,
) -> tuple[bool, bool]:
    """(asked on, withheld): what :func:`enabled` decides before refusing.

    The order: the keyword, then the variable, then a pragma, then the
    default. On, a native family row outside its reach is withheld. A
    retired feature: what every caller gets, never withheld."""
    if name in RETIRED:
        return RETIRED[name].answer, False
    if kwarg_value is not None:
        on = bool(kwarg_value)
    else:
        env = _env_value(FEATURES[name])
        on = default_on(name, context) if env is None else env
    return on, on and _withheld_here(name, solver, context)


def enabled(
    name: str,
    kwarg_value: object = None,
    *,
    context: str | None = None,
    solver: str | None = None,
) -> bool:
    """Whether `name` is on: the keyword's value when one was passed (not
    None), else its environment variable when set, else its default
    (:func:`default_on`: off, unless the feature is promoted and certified
    here). A native feature that is on outside its reach raises
    :class:`FeatureNotCertified`.

    On solver family `solver`, a native row outside its reach is off rather
    than refused (:func:`withheld`). A retired feature (:data:`RETIRED`) is
    what every caller gets, noted when asked otherwise, and never refused."""
    if name in RETIRED:
        _warn_removed_env()
        return _note_retired(name, kwarg_value)
    on, held = _decide(name, kwarg_value, solver, context)
    if held:
        return False
    if on:
        check(name, context)
    return on


def _withheld_here(name: str, solver: str | None, context: str | None) -> bool:
    if name in RETIRED:
        return False
    fam = family(name, solver)
    if fam is None or fam.kind != "native":
        return False
    context = _CONTEXT.get() if context is None else context
    return not certified(name, context, solver=solver)


def withheld(
    name: str,
    kwarg_value: object = None,
    *,
    context: str | None = None,
    solver: str | None = None,
) -> bool:
    """Whether `name` was asked for on family `solver` and stayed off because
    that family's row is native and outside its reach here (:func:`enabled`'s
    soft refusal), so a solver can say why it did not reuse. A retired
    feature never is: nothing of it is left to withhold."""
    return _decide(name, kwarg_value, solver, context)[1]


def honours(name: str, solver: str) -> bool:
    """Whether the solver family `solver` (a :data:`SOLVERS` name, a solver
    class's ``FEATURE_SOLVER``) honours feature `name`. No family honours
    a retired one (:data:`RETIRED`): no solver reads it."""
    if name in RETIRED:
        return False
    return solver in FEATURES[name].solvers


def bind(
    solver: object,
    kind: str,
    *,
    deferred: tuple[str, ...] = (),
    **kwargs: object,
) -> dict[str, bool]:
    """Resolve the features a solver's constructor reads, for family `kind`.

    Each keyword is a feature's name and the constructor's value for its
    kwarg (None defers to the variable, then the default, as
    :func:`enabled`). A feature `kind` honours is resolved by
    :func:`enabled`, so a native one outside its reach refuses here; one the
    constructor reads that `kind` does not honour (a subclass's narrower
    set: SinusoidalGalerkinSolver runs SinusoidalSolver's constructor) is
    off, and its variable is not read.

    A feature withheld on `kind` (a native row outside
    its reach) is off, and its name is kept on ``solver.features_withheld``
    (:func:`withheld`).

    Every feature with a kwarg that `kind` honours must be passed, so the
    registry cannot name a family whose constructor never reads the feature.
    The answers, ``{name: on}`` in the keywords' order, are returned and kept
    on ``solver.features_bound``.

    `deferred` names the features the constructor takes but resolves later,
    where the feature first acts, so that a solve it never acts on does not
    refuse it outside its reach (razor's `exact_kernel_series`). Each must be
    a feature with a kwarg that `kind` honours, and is not passed as a value
    too. It is not resolved here, is absent from ``solver.features_bound``,
    and is kept on ``solver.features_deferred``.

    A keyword naming a RETIRED feature (:data:`RETIRED`), which a constructor
    keeps so an old caller does not fail, is accepted: one that asks for the
    deleted path is noted (:func:`retired_note`), and it is absent from
    ``solver.features_bound`` (there is nothing to resolve)."""
    if kind not in SOLVERS:
        raise ValueError(f"no solver family {kind!r} in the feature registry")
    for name in [n for n in kwargs if n in RETIRED]:
        _note_retired(name, kwargs.pop(name), stacklevel=4)
    retired = sorted(set(deferred) & set(RETIRED))
    if retired:
        raise TypeError(
            f"bind: {', '.join(retired)} is retired (momwire._features.RETIRED) and "
            "cannot be deferred: there is nothing left to resolve"
        )
    unknown = sorted((set(kwargs) | set(deferred)) - set(FEATURES))
    if unknown:
        raise TypeError(f"bind: no feature named {', '.join(unknown)}")
    for name in deferred:
        if FEATURES[name].kwarg is None or kind not in FEATURES[name].solvers:
            raise TypeError(
                f"bind: {kind} cannot defer {name}: it is not a constructor "
                "keyword of this family"
            )
        if name in kwargs:
            raise TypeError(f"bind: {name} is both deferred and passed a value")
    missing = [
        name
        for name, f in FEATURES.items()
        if f.kwarg is not None
        and kind in f.solvers
        and name not in kwargs
        and name not in deferred
    ]
    if missing:
        raise TypeError(
            f"bind: {kind} honours {', '.join(missing)} but its constructor "
            "does not read it"
        )
    bound: dict[str, bool] = {}
    held: list[str] = []
    for name, value in kwargs.items():
        if not honours(name, kind):
            bound[name] = False
            continue
        if _decide(name, value, kind, None)[1]:
            held.append(name)
            bound[name] = False
        else:
            bound[name] = enabled(name, value, solver=kind)
    solver.features_bound = bound
    solver.features_withheld = tuple(held)
    solver.features_deferred = tuple(deferred)
    return bound


def active() -> list[str]:
    """The features the environment turns on, in registry order (a
    default-on one only when its variable says on, not by its default)."""
    return [name for name, f in FEATURES.items() if _env_on(f)]


# The executable a basis name selects, by its level family. Keys are the
# names an executable or a caller may spell: the long form, the short form
# and the build tokens (`MW_EXE_BASIS` in standalone/CMakeLists.txt, which
# are CMake cache values, not names a user types). A deprecated spelling is
# canonicalised before the lookup (`_basis_names.canonical_engine`).
_EXE_BASES = {
    "nec5-razor2p": "nec5-bs2-razor2p",
    "razor2p": "nec5-bs2-razor2p",
    "nec5-bs2": "nec5-bs2-razor2p",
    "bs2": "nec5-bs2-razor2p",
    "bspline_nec5": "nec5-bs2-razor2p",
    "nec42-bs2": "nec42-bs2",
    "bspline_nec42": "nec42-bs2",
    "nec42-sinusoidal": "nec42-sinusoidal",
    "sin42": "nec42-sinusoidal",
    "nec2c-sinusoidal": "nec2c-sinusoidal",
    "nec2c_sin": "nec2c-sinusoidal",
}


def _os(platform: str | None) -> str:
    p = sys.platform if platform is None else platform
    if p.startswith("linux"):
        return "linux"
    if p.startswith(("win", "cygwin")):
        return "windows"
    if p == "darwin" or p == "macos":
        return "macos"
    raise ValueError(f"no support level for platform {p!r}")


# The solver family each basis spelling runs, for line 2 (`stamp`): a front
# end's basis names (`momwire.deck.BASES`), the executables' build tokens and
# names, and the long engine names. "" is a family that honours no feature
# (the pulse family's HarringtonSolver); a spelling not listed is unknown
# (`basis_solver` returns None). tests/test_feature_solvers_1980.py holds the
# roster's names to their classes' `FEATURE_SOLVER`. "hmatrix" and "arrayblock"
# run BSplineSolver's constructor, so they are that family; their accelerated
# solve reads none of its features and only their dense fallback does, which
# a table keyed on the basis cannot tell apart deck by deck.
_BASIS_SOLVERS = {
    "bs2": "bspline",
    "bs1": "bspline",
    "hmatrix": "bspline",
    "arrayblock": "bspline",
    "nec5-bs2": "bspline",
    "nec42-bs2": "bspline",
    "bspline_nec5": "bspline",
    "bspline_nec42": "bspline",
    "razor2p": "razor",
    "nec5-razor2p": "razor",
    "sinusoidal": "sinusoidal",
    "nec42-sinusoidal": "sinusoidal",
    "sin42": "sinusoidal",
    "nec2c-sinusoidal": "sinusoidal",
    "nec2c_sin": "sinusoidal",
    "sg": "sinusoidal_galerkin",
    "pulse": "",
}


def basis_solver(basis: str | None) -> str | None:
    """The solver family (:data:`SOLVERS`) basis name `basis` runs, ``""``
    for one that honours no feature, or None when the name is not known.
    A deprecated spelling reads as its canonical name, silently: this is
    asked while printing, where the front end has already warned."""
    return _BASIS_SOLVERS.get(canonical_engine(basis or "", warn=False))


_UNSET: object = object()


def _loaded_variant() -> str | None:
    """The accelerator variant this process loaded (``"avx2"``, ``"sse2"``,
    ``"legacy"``), or None when it runs pure Python. Read from `_accel`,
    whose import is deferred to the call so this module stays light."""
    from . import _accel

    return _accel.VARIANT


def current_level(
    context: str = "python",
    *,
    basis: str | None = None,
    platform: str | None = None,
    variant: str | None = _UNSET,  # type: ignore[assignment]
    toolchain: str | None = None,
) -> int:
    """The support level (1-based) of the running configuration.

    `context` is ``"python"`` (momwire imported by a Python program, as
    antennaknobs does), ``"dropin"`` (the Python drop-in engine) or ``"exe"`` (a
    standalone executable, whose `basis` then names it). `platform` defaults
    to this process's ``sys.platform``.

    On Linux the Python context splits by accelerator `variant`: ``"avx2"``
    is level 1 (the hosted app), anything else is ``ak-linux-sse2``. That
    covers ``"sse2"``, the ``"legacy"`` build, and None (no accelerator
    loaded, pure Python), which runs on the CPUs the sse2 variant is for or
    on a failed load, and is no more certified than they are. `variant`
    defaults to the loaded one (:func:`_loaded_variant`); it is read only
    for Linux Python.

    `toolchain` splits the Windows nec5 executables: ``"mingw"`` is the
    single-file MinGW-w64 build, a level of its own because its libm and
    vector math are not MSVC's; anything else is the MSVC build. Python never
    runs as the MinGW build, so only a caller asking about that executable
    passes it (`exe_level()` in standalone/momwire_razor2p.cpp answers for
    the executable itself)."""
    os_name = _os(platform)
    if context == "python":
        if os_name == "linux":
            if variant is _UNSET:
                variant = _loaded_variant()
            return _level("ak-linux-avx2" if variant == "avx2" else "ak-linux-sse2")
        return _level("ak-windows" if os_name == "windows" else "macos")
    if context == "dropin":
        return _level("macos" if os_name == "macos" else "dropin-linux-windows")
    if context == "exe":
        family = _EXE_BASES.get(canonical_engine(basis or "", warn=False))
        if family is None:
            raise ValueError(f"no standalone executable for basis {basis!r}")
        if family == "nec5-bs2-razor2p":
            if os_name != "windows":
                return _level("exe-nec5-bs2-razor2p-linux-macos")
            if toolchain == "mingw":
                return _level("exe-nec5-bs2-razor2p-windows-mingw")
            return _level("exe-nec5-bs2-razor2p-windows")
        return _level(f"exe-{family}")
    raise ValueError(f"context must be python, dropin or exe, not {context!r}")


def certified(
    name: str,
    context: str = "python",
    *,
    basis: str | None = None,
    platform: str | None = None,
    variant: str | None = _UNSET,  # type: ignore[assignment]
    toolchain: str | None = None,
    solver: str | None = None,
) -> bool:
    """Whether `name` is certified where it is running: on solver family
    `solver`, as far as that family's row reaches (:func:`family`), else as
    far as the feature does. A retired feature (:data:`RETIRED`) is: what
    every caller now gets is the default path, which runs everywhere."""
    if name in RETIRED:
        return True
    level = current_level(
        context, basis=basis, platform=platform, variant=variant, toolchain=toolchain
    )
    fam = None if solver is None else family(name, solver)
    return level <= (FEATURES[name].reach if fam is None else fam.reach)


def check(name: str, context: str | None = None) -> None:
    """Refuse a NATIVE feature outside its reach; a Python one always runs.
    `context` defaults to the running one (:func:`context_scope`). A retired
    one (:data:`RETIRED`) has no route left to refuse."""
    if name in RETIRED:
        return
    context = _CONTEXT.get() if context is None else context
    feature = FEATURES[name]
    if feature.kind != "native" or certified(name, context):
        return
    level = current_level(context)
    raise FeatureNotCertified(
        f"{name} is not certified for the {context} route on {_os(None)} "
        f"(support level {level}, {LEVELS[level - 1].id}; it reaches level "
        f"{feature.reach}, {LEVELS[feature.reach - 1].id}); unset "
        f"{feature.env} to run without it"
    )


def _runs_on(name: str, solver: str, context: str) -> bool:
    """Whether feature `name`, on in the environment, runs on family `solver`:
    the family honours it and does not withhold it (a native family row
    outside its reach, :func:`withheld`)."""
    return honours(name, solver) and not _withheld_here(name, solver, context)


def stamped(
    context: str | None = None,
    solver: str | None = None,
    basis: str | None = None,
) -> list[str]:
    """The names :func:`stamp` puts on line 2, in its order: the features the
    environment turns on where their default is off and that run on `solver`
    (None: every one on), less those inert on `basis` (`Feature.inert`;
    None: none is). Line 2 names a feature TRIED, never one served; the
    printout's served notes (`momwire._served`) say which served. A feature
    that cannot act on the basis is not tried there, and one that acts or not
    by the deck (`Feature.stamp_acted`) is named only where a solve since the
    last header recorded it acting (`_served.acted`)."""
    context = _CONTEXT.get() if context is None else context
    canon = None if basis is None else canonical_engine(basis, warn=False)
    return [
        n
        for n in active()
        if not default_on(n, context)
        and (solver is None or _runs_on(n, solver, context))
        and canon not in FEATURES[n].inert
        and not (FEATURES[n].stamp_acted and _served.acted(n) is False)
    ]


def stamp(
    context: str | None = None,
    solver: str | None = None,
    basis: str | None = None,
) -> str:
    """What a printout's line 2 adds for the features the environment turns
    on where their default is off: ``""`` when there are none (the line is
    then byte-identical to one without features), else ``"+a+b"``, followed
    by ``" uncertified on this platform"`` when any of them is outside its
    reach here as it runs (:func:`_certified_as_run`: its family row's reach
    on a family that has one), `context` defaulting to the running one. A
    default-on feature is never named: on, it is the stable path; turned
    off, the printout is the one before it was promoted.

    `solver` is the running solver's family (:data:`SOLVERS`, or ``""`` for
    one that honours none; :func:`basis_solver`): only the features that run
    on it are named (:func:`_runs_on`), so a variable that solver ignores
    never reaches line 2 (momwire#1980). None, a caller that does not know
    the solver, names every feature on. `basis`, the running basis's name,
    leaves out a feature inert on it (`Feature.inert`)."""
    context = _CONTEXT.get() if context is None else context
    names = stamped(context, solver, basis)
    if not names:
        return ""
    text = "".join(f"+{n}" for n in names)
    if not all(_certified_as_run(n, solver, context) for n in names):
        text += " uncertified on this platform"
    return text


def _certified_as_run(name: str, solver: str | None, context: str) -> bool:
    """Whether `name`, on in the environment, runs certified here: it is
    certified, and so is its row for family `solver` when it has one (with
    `solver` None, every family's row the environment turns it on for that
    is not withheld). A feature reaches as far as its widest family; what
    runs on a family is that family's row. A retired one: True, as
    :func:`certified` (it is never on in the environment, :func:`active`)."""
    if name in RETIRED:
        return True
    if not certified(name, context):
        return False
    feature = FEATURES[name]
    for fam in feature.families:
        if solver is not None and fam.solver != solver:
            continue
        if solver is None and not _env_on(feature):
            continue
        if _withheld_here(name, fam.solver, context):
            continue
        if not certified(name, context, solver=fam.solver):
            return False
    return True
