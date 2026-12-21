"""The NEC-5 printout, top down: the header, the refusal frame, the results.

Layout is the contract; the numbers (when later units add them) are momwire's.
Everything in this module was derived from CAPTURED INPUT/OUTPUT ONLY — the
decks EZNEC wrote and the printouts the Windows engine left behind, kept under
``tests/fixtures/eznec/`` — and from the two interface studies:

* antennaknobs ``docs/status/2026-08-16-eznec-nec5-dialect-capture.md``
  (invocation protocol, the error convention, the stamp echo)
* antennaknobs ``docs/status/2026-08-20-eznec-nec5-scored-matrix.md``
  (the scored ladder and its normalizations)

No NEC-5 source, algorithm, or internal structure is described or relied on
here, and none may be: the binary is user-licensed and export-controlled.
What is reproduced is the shape of bytes a user's own engine already printed.

Why the header alone is worth a unit
------------------------------------
EZNEC does not read the engine's exit status at all; it reads the printout,
and it decides whether the printout belongs to THIS run by looking for the
comment block echoed back at the top.  EZNEC stamps the launch time into the
deck as a ``CM`` card, so that echo is the only thing in the file that
distinguishes one run from another.  A printout without it is rejected as
"written earlier from another calculation" and no message of any kind — not
even a refusal — reaches the user (capture doc, "Error convention").

So the header is not decoration.  It is the envelope every later unit's
results, and every refusal this engine will ever emit, has to travel in.

What U3 adds, and what it refuses to know
-----------------------------------------
Everything from ``- - - STRUCTURE SPECIFICATION - - -`` to ``RUN TIME``.
:func:`render_printout` is a FORMATTER: it is handed a :class:`RunData` full
of numbers and lays them out in the captured columns.  It computes no
physics — not a wavelength from a frequency, not a magnitude from a real and
an imaginary part, not an efficiency from two powers.  Everything printed is
carried, because a formatter that recomputes one printed value from another
turns a rounding difference into a byte difference, and because the numbers
belong to U4/U5 and the columns belong here.

Every column width, every blank column and every float format below was
MEASURED off the captured printouts in ``tests/fixtures/eznec/printouts/``
and is cited by capture id where a reader might reasonably doubt it.  The
round-trip gate in ``tests/test_eznec_printout.py`` re-derives a
:class:`RunData` from each captured printout and re-renders it, so a width
that is wrong anywhere is a failing test rather than a comment.  There were
ten of those printouts when this module was written and there are FIFTY-SEVEN
since #504 U3, momwire#511 and momwire#516; a citation reading "the ten
captures" below means the ten this module measured a rule from, not the corpus
it now answers.
"""

from __future__ import annotations

import functools
import math
import os
import re
from dataclasses import dataclass
from typing import NamedTuple

from ... import _features, _served
from ..._basis_names import canonical_basis, deprecation_note, spelling
from ...deck._cards import Card, parse_card
from ...deck._nec4 import catenary_length, helix_vertices
from ...deck._nec5 import Nec5Deck

__all__ = [
    "STUB_REFUSAL",
    "ENVIRONMENT_FINITE_GROUND",
    "ENVIRONMENT_FREE_SPACE",
    "ENVIRONMENT_PERFECT_GROUND",
    "ChargeRow",
    "GroundMedium",
    "LineRow",
    "LoadRow",
    "NearFieldBlock",
    "NearFieldRow",
    "NetworkRow",
    "PatternBlock",
    "PatternRow",
    "PortRow",
    "PowerBudget",
    "RunData",
    "WireCurrentRow",
    "render_header",
    "render_printout",
    "render_refusal",
]

# U1's stub refusal.  Since U4 nothing in the captured corpus reaches it: the
# dialect front end refuses an unknown card by name, :mod:`._serve` refuses a
# deck above rung 1 by name, and everything else is answered.  It survives as
# the shell's last line of defence — a deck that fails somewhere none of those
# three foresaw still comes back with a sentence rather than an empty file.
STUB_REFUSAL = "NEC-5 DIALECT NOT YET SERVED BY THIS ENGINE"

# --------------------------------------------------------------------------
# the header, column by column
# --------------------------------------------------------------------------
#
# Measured from all ten byte-gate printouts in tests/fixtures/eznec/printouts/
# (capture ids 0010, 0012, 0013, 0014, 0016, 0017, 0019, 0035, 0043, 0044).
# The skeleton is identical in every one of them; the echoed comment lines
# differ, and they differ exactly as their decks do.
#
# ONE line departs from the captures on purpose, and it is the only one:
# LINE 2, the licensed engine's build tag, carries THIS engine's stamp
# instead (:func:`engine_stamp`).  Everything else — the form feed, the
# blanks, the banner box, the comment box, the header tail — stays
# byte-identical, and the byte-gates normalize line 2 by POSITION rather than
# by content (fixture manifest, ``normalizations``).

# A bare "1" — a Fortran carriage-control form feed, printed literally by
# every capture.  Line 2 is the stamp; three blanks follow it.
_FORM_FEED = "1"
_PROLOGUE_TAIL: tuple[str, ...] = ("", "", "")

# --------------------------------------------------------------------------
# line 2: which engine answered this printout
# --------------------------------------------------------------------------
#
# In every capture line 2 is the engine's own build tag, which makes it the
# one line in the header where an ENGINE IDENTITY already lives — so it is
# where this engine writes its own, and nothing else in the header moves.
# The two things downstream actually reads are untouched: EZNEC's
# belongs-to-this-run check reads the comment box's launch stamp, and the
# table readers key on headings.
#
# Three fields, because three things move a printed number: the release, the
# formulation the launcher name selected, and which compiled kernel loaded.
# A printout a tester mails back has to answer all three without them having
# to remember which exe they double-clicked.
_STAMP_PREFIX = " momwire "

# Under 80 columns in EVERY case, and the basis field is why that needs
# enforcing rather than asserting: the basis rides on the LAUNCHER FILENAME
# (`scripts/eznec_freeze/entry.py`), so its length and its characters are the
# user's.  A long name loses its tail; it never pushes the variant off the
# line or wraps one printout line into two.
_STAMP_COLUMNS = 79

# The overlay marker's ceiling (momwire#1277).  One stale release reads
# "(stale: 0.66.0)"; a folder that has collected so many that the list would
# crowd the basis out says how many instead.
_STAMP_MARKER_COLUMNS = 30

# The three fields' stand-ins when there is nothing true to print.  Each is a
# statement, not a placeholder: "unknown" means this process has neither a
# baked build version (a frozen bundle's, momwire#1277) nor package metadata
# (a source tree with nothing installed), "none" is what `momwire.accelerator_variant` reports
# when no compiled extension loaded and every solve in this process is the
# pure-Python one, and "-" is the empty launcher suffix — a name that asked
# for a basis and named none, which refuses per deck and must not read as a
# three-field line.
_STAMP_UNKNOWN_VERSION = "unknown"
_STAMP_NO_VARIANT = "none"
_STAMP_UNNAMED_BASIS = "-"

# The feature stamp's own give (momwire#2324).  `_features.stamp` ends in
# " uncertified on this platform" outside a feature's reach.  When the whole
# line does not fit, that suffix shortens to " uncertified" (the word the
# readers look for stays), and then the trailing `+name` tokens past the first
# give way to one "+..." marker; each `+name` that remains is whole.  The
# FIRST name is never cut, so a stamp that is one long token still wins over
# the basis the way it always did (the order of sacrifice's last step).
_STAMP_UNCERTIFIED_LONG = " uncertified on this platform"
_STAMP_UNCERTIFIED_SHORT = " uncertified"
_STAMP_MORE = "+..."
_FEATURE_WORD = re.compile(r"\+\w+(?:\+\w+)*")


@functools.cache
def _momwire_version() -> str:
    """The running release, or ``unknown`` — never an exception.

    One owner, :func:`momwire_serve_client.momwire_version`, which the SimNEC
    portal's probe and both thin clients read as well: a frozen bundle's BAKED
    version first (momwire#1277), the installed metadata only as the fallback
    for a source or pip install.  An editable install reports the version
    recorded at ``pip install -e`` time, so a dev box that skipped the
    reinstall after a bump stamps the stale number.

    Read ONCE per process (momwire#1445): the resident server stamps every
    printout it answers, and the release it is running cannot change under
    it, while the lookup cost ~5 ms a solve.  Tests that fake the version
    clear the cache (``_momwire_version.cache_clear()``).
    """
    import momwire_serve_client

    return momwire_serve_client.momwire_version() or _STAMP_UNKNOWN_VERSION


def _overlay_marker(version: str) -> str:
    """``"(stale: 0.66.0)"`` when the bundle carries other releases' metadata.

    A release zip extracted over an older install leaves the older
    ``momwire-*.dist-info`` behind (momwire#1277).  The engine still runs —
    the code is whatever was extracted last, and refusing would cost the user
    a printout over a cosmetic leftover — but the stamp says so, so a mailed-in
    ``NEC5.OUT`` shows a mixed folder instead of hiding it.  Empty on a clean
    bundle and everywhere outside one.
    """
    import momwire_serve_client

    stale = momwire_serve_client.stale_versions(version)
    if not stale:
        return ""
    marker = f"(stale: {','.join(stale)})"
    if len(marker) > _STAMP_MARKER_COLUMNS:
        marker = f"(stale: {len(stale)} versions)"
    return marker


def _accelerator_variant() -> str:
    """Which compiled variant this process loaded, by its own label.

    Read off ``momwire.accelerator_variant`` at CALL time rather than bound at
    import: the package attribute is the one owner of that label, and the
    stamp has to report the process it is printing from.
    """
    from ... import accelerator_variant

    return _STAMP_NO_VARIANT if accelerator_variant is None else accelerator_variant


def _stamp_field(text: object) -> str:
    """One whitespace-free field, or ``""`` when there is nothing to print.

    Whitespace becomes ``_`` rather than being folded out: the basis comes
    from a filename, and a name with a space in it would otherwise print as
    one glued word or as an extra field.
    """
    return "_".join(str("" if text is None else text).split())


def engine_stamp(basis: str) -> str:
    """Line 2: ``" momwire <version> <basis> <variant>[ (stale: <v>,...)][ +<feature>...]"``.

    The ``+<feature>`` tail names the experimental features that are on
    and that the solver ``basis`` runs honours (:func:`momwire._features.stamp`,
    :func:`momwire._features.basis_solver`; a basis it does not know names
    every one on), with ``uncertified on this platform``
    after them when the running route (the portal, under
    :func:`momwire.dropin.nec5._shell.render`) is outside a feature's reach here;
    it is absent when every feature is off.

    The trailing marker appears only in an OVERLAID frozen bundle
    (:func:`_overlay_marker`).  It rides on line 2 rather than on a line of
    its own because line 2 is already free text that EZNEC accepts, and every
    byte gate masks it by position — a new line would renumber the printout.

    ``basis`` is the name that was THREADED to this printout — the launcher
    filename's suffix, or the seam's default. A deprecated spelling
    (`momwire._basis_names.BASIS_ALIASES`) stamps its CANONICAL name, so the
    field reads the same for every spelling of one solver, and the tail
    names the spelling that was used (``(renamed from razor-2p)``,
    momwire#2091): a bug report still says which file answered, and the
    user learns the name to switch to. It rides at the END of the tail,
    after the overlay marker and the features, because it is the one part
    of line 2 that goes away by itself when the user renames the file.
    """
    version = _stamp_field(_momwire_version()) or _STAMP_UNKNOWN_VERSION
    variant = _stamp_field(_accelerator_variant()) or _STAMP_NO_VARIANT
    marker = _overlay_marker(version)
    # The experimental features the environment turned on (`_features`) that
    # this basis's solver honours (momwire#1980: a variable it ignores is
    # not named), and whether this platform is outside any one's reach.
    # Nothing when none is on, so a flags-off line 2 is the line it always
    # was.
    features = _features.stamp(solver=_features.basis_solver(basis), basis=basis)
    fixed = " ".join(part for part in (marker, features) if part)
    # A deck's pragma card this route ignores (`_features.pragma_note`):
    # after the features, before the rename note.
    pragmas = _features.pragma_note()
    rename = deprecation_note(basis) or deprecation_note(spelling())
    if rename:
        basis = canonical_basis(basis, warn=False)
    return compose_stamp(basis, version, variant, fixed, pragmas, rename)


def served_notes(basis: str) -> list[str]:
    """The notes saying whether each feature line 2 names served the solves
    since the last header (`momwire._served`), for the blank lines under
    line 2. None when line 2 names no such feature, so a printout that tries
    none is byte-identical to one from before the notes."""
    names = _features.stamped(solver=_features.basis_solver(basis), basis=basis)
    if not names:
        _served.take()  # what these solves recorded is no header's to say
        return []
    from ._shell import transliterate  # _shell imports this module

    return _served.notes(names, transliterate)


def _note_groups(notes: str) -> list[str]:
    """The parenthesised notes of a pragma-note string, joined by ``") ("``
    (their values never hold a blank, so the join is unambiguous)."""
    return notes.replace(") (", ")\x00(").split("\x00") if notes else []


_RENAMED_FROM = "(renamed from "


def _short_rename(rename: str, basis: str) -> str:
    """``(renamed from momwire-nec5-razor2p-sse2)`` -> ``(renamed from -sse2)``:
    what follows the current basis name in the old name (momwire#2201), or
    ``(renamed)`` when the old name holds no such tail."""
    if not (rename.startswith(_RENAMED_FROM) and rename.endswith(")")):
        return rename
    old = rename[len(_RENAMED_FROM) : -1]
    at = old.find(basis) if basis else -1
    tail = old[at + len(basis) :] if at >= 0 else ""
    return f"{_RENAMED_FROM}{tail})" if tail else "(renamed)"


def _shrink_fixed(fixed: str, budget: int) -> str:
    """``fixed`` made to fit ``budget`` columns, keeping every ``+name`` it
    shows whole: the long uncertified suffix goes to its short form, then
    names from the END are replaced by one ``+...`` (the first stays).  A
    ``fixed`` that already fits is returned unchanged."""
    if len(fixed) <= budget:
        return fixed
    fixed = fixed.replace(_STAMP_UNCERTIFIED_LONG, _STAMP_UNCERTIFIED_SHORT)
    found = _FEATURE_WORD.search(fixed)
    if len(fixed) <= budget or found is None:
        return fixed
    head, tail = fixed[: found.start()], fixed[found.end() :]
    names = found.group().split("+")[1:]
    for keep in range(len(names) - 1, 0, -1):
        words = "".join(f"+{n}" for n in names[:keep]) + _STAMP_MORE
        if len(head + words + tail) <= budget:
            return head + words + tail
    return head + f"+{names[0]}" + (_STAMP_MORE if len(names) > 1 else "") + tail


def compose_stamp(
    basis: str,
    version: str,
    variant: str,
    fixed: str,
    pragmas: str = "",
    rename: str = "",
) -> str:
    """Line 2 from its parts, cut to :data:`_STAMP_COLUMNS` in a fixed order.

    ``fixed`` is the overlay marker and the feature stamp, already joined; it
    is cut only by step 5 below, and then only to shorter wording or whole
    ``+name`` tokens, because it says which numbers to distrust.  When the whole
    line does not fit, the pieces that are only informational go first, so
    the BASIS NAME survives (momwire#2158: it is the field a bug report most
    needs, since it says which engine answered):

    1. the pragma notes' names, ``(pragma ignored: a, b)`` -> ``(pragma ignored)``
       (and ``(pragma overridden: V=0)`` -> ``(pragma overridden)``);
    2. the pragma notes;
    3. the rename note's old name, ``(renamed from x-sse2)`` -> ``(renamed from -sse2)``
       (the tail after the basis name; ``(renamed)`` when it has none)
       (momwire#2201: a deprecated executable name is long enough that the
       whole note cannot sit after a feature stamp);
    4. the rename note, which goes away by itself when the file is renamed;
    5. the feature stamp's own give (:func:`_shrink_fixed`, momwire#2324):
       ``uncertified on this platform`` -> ``uncertified``, then the
       ``+name`` tokens after the first -> ``+...``;
    6. only then the basis name, to whatever room is left (and when even
       step 5 would not let the whole basis fit, the stamp stays whole).

    Each step is taken only while the whole basis still does not fit, so a
    line that fits is byte-identical to the uncut one, and a basis too long
    for any room has already lost every note.  The C++ ``engine_stamp``
    (``_nec5_printout_core.cpp``) takes the same steps.
    """
    short = " ".join(
        g.split(": ", 1)[0] + ")" if ": " in g else g for g in _note_groups(pragmas)
    )
    short_rename = _short_rename(rename, _stamp_field(basis))
    name = _stamp_field(basis)
    fixed_cols = len(_STAMP_PREFIX) + len(version) + len(variant) + 2
    chosen = ""
    for pragma, note, shrink in (
        (pragmas, rename, False),
        (short, rename, False),
        ("", rename, False),
        ("", short_rename, False),
        ("", "", False),
        ("", "", True),
    ):
        # step 5 is reached only once every note is gone
        budget = _STAMP_COLUMNS - fixed_cols - 1 - len(name)
        part = _shrink_fixed(fixed, max(budget, 1)) if shrink else fixed
        if shrink and len(part) > budget:
            part = fixed  # a basis too long for any room keeps the stamp whole
        chosen = " ".join(x for x in (part, pragma, note) if x)
        tail = f" {chosen}" if chosen else ""
        if len(name) <= _STAMP_COLUMNS - fixed_cols - len(tail):
            break
    tail = f" {chosen}" if chosen else ""
    room = _STAMP_COLUMNS - fixed_cols - len(tail)
    name = name[: max(room, 0)] or _STAMP_UNNAMED_BASIS
    # The clamp is belt and braces for the two fields this function does not
    # bound (a metadata version is short in practice, and the variant labels
    # are a closed set), so the column limit holds without trusting either.
    return f"{_STAMP_PREFIX}{version} {name} {variant}{tail}"[:_STAMP_COLUMNS]


_BANNER_INDENT = " " * 32
_BANNER_RULE = "*" * 47


def _banner(code: str) -> tuple[str, ...]:
    """The boxed code name: ``(NEC-5)`` and ``(NEC-4.2)`` both left-aligned
    in the same 47-column box, which reproduces each capture's own padding
    (four blanks before the closing ``*`` in NEC-5's, two in NEC-4.2's)."""
    title = f"*  NUMERICAL ELECTROMAGNETICS CODE ({code})".ljust(46) + "*"
    return (
        _BANNER_INDENT + _BANNER_RULE,
        _BANNER_INDENT + "*" + " " * 45 + "*",
        _BANNER_INDENT + title,
        _BANNER_INDENT + "*" + " " * 45 + "*",
        _BANNER_INDENT + _BANNER_RULE,
        "",
        "",
        "",
        "",
    )


_BANNER = _banner("NEC-5")

# EZNEC's External NEC-4.2 slot (momwire#1295).  The licensed NEC-4.2 prints
# NO build tag: its line 2 is blank, and three blanks (not four) separate the
# form feed from the banner.  This engine's stamp takes that blank line 2, so
# the two printouts stay line for line, and only the banner's code name
# differs from the NEC-5 header.
_NEC4_BANNER = _banner("NEC-4.2")
_NEC4_PROLOGUE_TAIL: tuple[str, ...] = ("", "")

# The comment box is 80 columns wide and starts four columns left of the text
# it wraps — and the text OVERRUNS it on the right, to column 103.  That is
# not a transcription slip: the box rule and the comment lines are written by
# different formats, and the echo's field is wider than the box.  Reproduced
# as observed.
_BOX_RULE = " " * 22 + "*" * 58

# An echoed comment line is 25 blanks followed by the card's columns 3-80,
# blank-padded to that full 78-column field — so an empty ``CM`` echoes as 103
# spaces, trailing blanks and all.  Reading the text POSITIONALLY (columns
# 3-80) rather than by stripping the mnemonic and a space is the one place
# U1 chose a model over a measurement: every captured card is either bare
# ``CM``/``CE`` or ``CM `` + text, so the two readings agree on all 49 decks
# and differ only on a card with two spaces after the mnemonic, which no
# capture contains.  The positional reading is what a fixed-format engine
# does, so it is the safer guess; if a future capture ever disagrees, this
# is the line to change.
_ECHO_INDENT = " " * 25
_ECHO_TEXT_COLUMNS = slice(2, 80)
_ECHO_WIDTH = 78

# Five blank lines separate the comment box from the STRUCTURE SPECIFICATION
# heading, which is where the header ends and U3's renderer begins.
_HEADER_TAIL: tuple[str, ...] = ("", "", "", "", "")

# The refusal frame, verbatim from the fault-injection experiment (capture doc,
# "Refusals can speak"): one leading space, five asterisks, the words, and the
# reason.  That exact line reached the operator through EZNEC's own viewer.
_ERROR_PREFIX = " ***** NEC ERROR - "


def comment_cards(deck_text: str) -> list[str]:
    """The deck's leading comment block, as the text each card echoes.

    NEC's comment block is the run of ``CM`` cards at the top of the deck,
    terminated by ``CE`` — and ``CE`` echoes too, as its own (usually empty)
    line, which is why a five-``CM`` deck prints six comment lines.  Anything
    after ``CE``, and anything that is not a comment card, belongs to U2.
    """
    texts: list[str] = []
    for line in deck_text.splitlines():
        mnemonic = line[:2].upper()
        if mnemonic == "CM":
            texts.append(line[_ECHO_TEXT_COLUMNS])
        elif mnemonic == "CE":
            texts.append(line[_ECHO_TEXT_COLUMNS])
            break
        else:
            break
    return texts


def _comment_box(deck_text: str) -> list[str]:
    """The boxed comment echo — the stamp EZNEC checks a printout's age by."""
    return [
        _BOX_RULE,
        "",
        *(_ECHO_INDENT + text.ljust(_ECHO_WIDTH) for text in comment_cards(deck_text)),
        "",
        _BOX_RULE,
    ]


def _resolved_basis(basis: str | None) -> str:
    """``basis``, or the seam's own default when a caller named none.

    ``None`` rather than ``_serve.BASIS`` as the default in the signatures
    below because :mod:`._serve` imports THIS module: the default has exactly
    one owner and it is that module's ``BASIS``, so it is read from there at
    call time instead of being copied here.
    """
    if basis is not None:
        return basis
    from ._serve import BASIS

    return BASIS


def render_header(
    deck_text: str | None, *, basis: str | None = None, dialect: str = "nec5"
) -> str:
    """The printout down to (not including) ``- - - STRUCTURE SPECIFICATION - - -``.

    ``basis`` names the formulation this printout's answer came from and
    reaches line 2's ENGINE stamp (:func:`engine_stamp`) — not to be confused
    with EZNEC's own launch stamp, which is a ``CM`` card echoed into the
    comment box below.  ``None`` means the seam's default.  Every call path
    that HAS a basis passes it, refusals included: a refusal has to say which
    engine refused as much as an answer has to say which engine answered.

    ``deck_text`` of ``None`` is the one case with no comment box to print:
    the input file could not be read at all, so there are no ``CM`` cards to
    echo.  Such a printout cannot pass EZNEC's belongs-to-this-run check —
    nothing can, without the stamp — but it is still written, because the
    alternative (no file) sends EZNEC down the "check where you installed the
    NEC program" path and blames the user's configuration for a read error.

    ``dialect`` is the EZNEC slot: ``"nec4"`` prints the NEC-4.2 banner and
    prologue (:data:`_NEC4_BANNER`), anything else the NEC-5 ones.

    The blank lines under line 2 carry the served notes
    (:func:`served_notes`, momwire#2186) for the features line 2 names that
    the solves since the last header tried; a header with none to say is
    the one it always was.

    Line endings are LF.  The captured printouts are the Windows engine's, so
    they arrived CRLF; the byte-gates normalize before comparing (see the
    fixture manifest's ``normalizations`` key), and this engine writes the
    platform-neutral form.
    """
    nec4 = dialect == "nec4"
    basis = _resolved_basis(basis)
    lines = [
        _FORM_FEED,
        engine_stamp(basis),
        *(_NEC4_PROLOGUE_TAIL if nec4 else _PROLOGUE_TAIL),
        *(_NEC4_BANNER if nec4 else _BANNER),
    ]
    _served.place(lines, 2, served_notes(basis))
    if deck_text is not None:
        lines += _comment_box(deck_text)
    lines += _HEADER_TAIL
    return "\n".join(lines) + "\n"


def render_refusal(
    deck_text: str | None,
    reason: str,
    *,
    basis: str | None = None,
    dialect: str = "nec5",
) -> str:
    """A complete printout that refuses: the header, then one ``NEC ERROR`` line.

    The order is the contract.  With the echo intact and the results missing,
    EZNEC offers to show the operator the file, and whatever stands where the
    results would have been is what they read — so a refusal that names itself
    arrives as a sentence rather than as an unexplained failure.  Put the same
    line BEFORE the echo and the file is discarded as stale instead.
    """
    return (
        render_header(deck_text, basis=basis, dialect=dialect)
        + "\n"
        + _ERROR_PREFIX
        + reason
        + "\n"
    )


# ==========================================================================
# what a printout carries
# ==========================================================================
#
# One dataclass per table, and every one of them is dumb on purpose: floats,
# ints and tuples, no solver types, no derived quantities.  A row holds each
# number the row PRINTS — a current's real part, imaginary part, magnitude
# AND phase — because the engine printed four numbers and this module's job
# is to put four numbers back.


@dataclass(frozen=True)
class LoadRow:
    """One row of the ``STRUCTURE IMPEDANCE LOADING`` table.

    Three shapes, distinguished by :attr:`kind` (never more than one of
    :attr:`reactance` / :attr:`inductance`+:attr:`capacitance` /
    :attr:`conductivity` is set on any row):

    The FIXED-IMPEDANCE shape (``LD 4``, ``kind="FIXED IMPEDANCE"``) is
    captured in 0012/0014/0016/0017 (W7EL's ``Network Connection Test``,
    whose two ``LD 4,4,n,0,1.E+10,0.`` cards pin a virtual wire's nodes
    open).  :attr:`reactance` is optional because the captured rows leave
    the IMAGINARY column BLANK where the card wrote ``0.``

    The SERIES/PARALLEL shape (``LD 0``/``LD 1``, momwire#1085 — EZNEC never
    emits either, so no capture carries one) fills the RESISTANCE /
    INDUCTANCE / CAPACITANCE columns instead of IMPEDANCE (OHMS), and blanks
    whichever of the three the card wrote as ``0.`` — verified against our
    licensed materials (``tests/fixtures/eznec_ld01_1085/``): a zero
    component prints blank, not ``0.0000E+00``, the same convention
    :attr:`reactance` already follows.  :attr:`resistance`,
    :attr:`inductance` and :attr:`capacitance` are the card's own R, L, C —
    never an impedance evaluated at a frequency, which is a solve-time
    question this printout does not answer.

    :attr:`node_from` and :attr:`node_thru` are ``abs(LDTAGF)`` — the deck's
    own written field, NOT the decoded node.  0025's ``LD 4,1,-1`` printing
    ``1  1`` was read as "the decoded node" until momwire#1085's probe told
    two spellings of the same node apart: ``LD 4,tag,5,1,...`` (segment 5,
    end 1 — antennaknobs' own explicit-end spelling) decodes to node 4 but
    still prints ``5  5``, matching ``abs(5)`` and not the node.  The two
    readings only ever agreed before because the corpus's one negative
    spelling is always ``-1``, where ``abs(-1) == max(decoded_node, 1) == 1``
    either way.  The contrast with :class:`NetworkRow` still stands — the
    loading table carries no sign at all, where ``NETWORK DATA`` does.

    The WIRE shape (``LD 5``, momwire#1082, ``kind="WIRE"``) has no capture
    to measure against — the corpus's CONDUCTIVITY column had never carried
    a value before that issue — so it is built from the NEC standard's own
    column layout (present in every capture's header row) and verified
    against our licensed materials rather than against a printout in this
    tree.  :attr:`node_from` / :attr:`node_thru` are the SEGMENT RANGE as
    the ``LD`` card wrote it, not a node at all
    (:class:`~momwire.deck._nec5.Nec5Conductivity`); :attr:`tag` is 0 for
    the whole-structure spelling, which :func:`_load_row` prints as a BLANK
    ITAG rather than the digit 0 — the licensed engine's own row for the
    field report's deck.

    The PER-METRE shape (``LD 2`` / ``LD 3``, momwire#1088) is the fourth,
    ``kind="SERIES (PER METER)"`` / ``"PARALLEL (PER METER)"``: the same
    RESISTANCE / INDUCTANCE / CAPACITANCE cells the SERIES/PARALLEL shape
    fills, on a wider canvas.  Like the WIRE shape it addresses a
    SEGMENT RANGE and blanks a tag-0 ITAG; unlike either of the others, a
    ZERO FIELD PRINTS BLANK rather than as ``0.0000E+00`` — measured against
    our licensed materials, an ``LD 2`` with only an inductance prints its
    RESISTANCE and CAPACITANCE cells empty.  That is why all three of
    :attr:`resistance` / :attr:`inductance` / :attr:`capacitance` are
    optional here: absent is a cell the engine did not write.
    """

    tag: int
    node_from: int
    node_thru: int
    resistance: float | None = None
    reactance: float | None = None
    inductance: float | None = None
    capacitance: float | None = None
    conductivity: float | None = None
    inductance: float | None = None
    capacitance: float | None = None
    kind: str = "FIXED IMPEDANCE"


@dataclass(frozen=True)
class PortRow:
    """One row of ``ANTENNA INPUT PARAMETERS`` — and of its network twin.

    The two tables share a format exactly (compare 0012's lines under
    ``STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS`` with the ones
    under ``ANTENNA INPUT PARAMETERS``), so they share a row type.

    :attr:`end_index` is the trailing digit after the ``TAG``/``SEG.`` pair.
    On EZNEC's own sign-of-the-node-field spelling it tracks the DECK'S
    SIGN, 9 of 9 rows in the capture study's table ("Signed segment
    addressing", 2026-08-16): a positive node field prints 1, the ``-1``
    spelling of node 0 prints 2.  It is not a port number and not an
    end-one/end-two flag — ``DipTL1`` reports 2 on a card's end one — so it
    is carried as read rather than derived from anything here.

    On antennaknobs' own explicit end code (an ``EX`` card only, momwire#1092
    — ``TL``/``NT`` have no field to carry it) the SAME digit is still
    carried as read rather than derived from the node, but the field it is
    read from is different and the mapping is the INVERSE of the naive
    guess: measured against our licensed materials, an explicit end 1
    prints 2 and an explicit end 2 prints 1 —
    :func:`~momwire.dropin.nec5._serve._source_segment_and_end` is where that
    read happens for this row's producer.
    """

    tag: int
    segment: int
    end_index: int
    voltage: complex
    current: complex
    impedance: complex
    admittance: complex
    power: float


@dataclass(frozen=True)
class NetworkRow:
    """One row of ``NETWORK DATA``: two endpoints and a reciprocal Y matrix.

    The endpoints print as SIGNED SEGMENT numbers (0012: ``3   -10``), which
    is the engine's own rendering of the deck's ``(favored tag, node)``
    address and not something this module reconstructs.  0016 writes the same
    physical connection as ``2     9`` — same admittance, different address —
    which is exactly the distinction the W7EL gate exists to protect.
    """

    tag_from: int
    segment_from: int
    tag_to: int
    segment_to: int
    y11: complex
    y12: complex
    y22: complex


@dataclass(frozen=True)
class LineRow:
    """One row of ``NETWORK DATA``'s OTHER form: a ``TL`` card.

    The same table heading covers both, and the two rows START identically —
    four address fields then six ``E14.4`` cells, which is why 0012's ``NT``
    row and 0027's ``TL`` row line up column for column.  What differs is the
    COLUMN HEADINGS above them (an admittance matrix against an impedance, a
    length and two end shunts) and a seventh field the ``NT`` form has no room
    for: :attr:`crossed`, printed as ``STRAIGHT`` or ``CROSSED`` (0028's
    phase-reversal feeder is the corpus's only ``CROSSED``).

    :attr:`length_m` is the RESOLVED length in metres, not the card's field: a
    ``TL`` whose length field is zero prints the straight-line distance between
    the two addressed NODES (0028's four crossed lines all write ``0.`` and
    print 9.9764E-01 / 7.9826E-01 / 6.3831E-01 / 5.1090E-01, which are those
    node-to-node distances to every printed digit).  Resolving it is physics
    and belongs upstream; this row carries the number that was printed.
    """

    tag_from: int
    segment_from: int
    tag_to: int
    segment_to: int
    z0: float
    length_m: float
    shunt_a: complex
    shunt_b: complex
    crossed: bool = False

    @property
    def line_type(self) -> str:
        return "CROSSED" if self.crossed else "STRAIGHT"


@dataclass(frozen=True)
class WireCurrentRow:
    """One segment's row in the mixed-case ``Wire Currents`` table."""

    element: int
    tag: int
    center: tuple[float, float, float]
    length: float
    real: float
    imag: float
    magnitude: float
    phase_deg: float


@dataclass(frozen=True)
class ChargeRow:
    """One segment's row in ``Wire Charge Densities`` — the ``PQ`` block."""

    element: int
    tag: int
    center: tuple[float, float, float]
    length: float
    magnitude: float
    phase_deg: float


@dataclass(frozen=True)
class PowerBudget:
    """The four-or-five line ``POWER BUDGET`` block.

    :attr:`network_loss` is the fifth line, and carrying networks is not
    enough to earn it: 0012/0014/0016/0017/0018 print it, and 0027/0028 —
    which carry ``TL`` cards and print a whole ``NETWORK DATA`` table — do
    not.  What separates them is the SIGN (see :mod:`._serve`, "the budget's
    own arithmetic"), so the line is optional rather than zero, and whoever
    computes it decides whether there is one.
    """

    input_power: float
    radiated_power: float
    wire_loss: float
    efficiency_percent: float
    network_loss: float | None = None


class PatternRow(NamedTuple):
    """One direction's row of ``RADIATION PATTERNS``.

    A named tuple rather than a frozen dataclass since momwire#1448: SimNEC
    asks for a 1387-direction pattern on every engine call, and a frozen
    dataclass's ``__init__`` (one ``object.__setattr__`` per field) cost
    more per row than everything else the row builder does. The fields, their
    order and their immutability are unchanged, and the field order IS the
    printed column order, which lets the renderer hand a row straight to its
    one ``%`` template (``_PATTERN_ROW``).

    :attr:`sense` is a STRING, blank included.  The captures print ``LINEAR``
    / ``LEFT`` / ``RIGHT`` in that column and leave it EMPTY on rows whose
    total gain is the ``-999.99`` null (0013 line 186 against line 187), and
    the rule behind that blank belongs to whoever computes the field, not to
    whoever prints it.

    The nulls themselves are ordinary floats: ``-999.99`` is what the engine
    prints for a gain of zero and it formats like any other number.
    """

    theta_deg: float
    phi_deg: float
    vert_db: float
    hor_db: float
    total_db: float
    axial_ratio: float
    tilt_deg: float
    sense: str
    e_theta_magnitude: float
    e_theta_phase_deg: float
    e_phi_magnitude: float
    e_phi_phase_deg: float


@dataclass(frozen=True)
class PatternBlock:
    """One ``RP`` card's answer: its rows, and the trailer the 3-D form adds.

    ``XNDA`` 1001 (0013, 0035) closes with an average-power-gain line and a
    power-radiated line; ``XNDA`` 1000 (0010, 0044) closes with neither.  The
    trailer is carried as three optional numbers rather than as a flag, so
    the renderer never has to know which form asked.

    :attr:`range_m` and :attr:`range_phase_deg` are carried for an ``RP``
    with a nonzero range field (momwire#1230, SimNEC's writer): the heading
    then gains the ``RANGE=`` and ``EXP(-JKR)/R=`` lines and the field
    columns read ``VOLTS/M``. The rows already carry the scaled values.
    """

    rows: tuple[PatternRow, ...] = ()
    average_power_gain: float | None = None
    solid_angle_pi: float | None = None
    power_radiated_4pi: float | None = None
    range_m: float | None = None
    range_phase_deg: float | None = None
    # Over a finite ground the range form's LOWER MEDIUM line (momwire#1237).
    lower_range_mag: float | None = None
    lower_range_phase_deg: float | None = None
    # XNDA's D digit 1 (momwire#1503): the rows are DIRECTIVE gains, and the
    # first column line says so.
    directive: bool = False
    # XNDA's N digit 1 to 5: the NORMALIZED GAIN table after the pattern,
    # one (theta, phi, dB) cell a direction in the rows' order, each the
    # chosen gain less :attr:`normalization_db`. 0 prints no table.
    normalized_kind: int = 0
    normalization_db: float = 0.0
    normalized: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class NearFieldRow:
    """One observation point of a ``NEAR ELECTRIC``/``MAGNETIC FIELDS`` table.

    Three magnitudes and three phases, in the printout's own column order
    (x, y, z), against the point they were read at.  The point is in METRES
    and unnormalized — the only geometry table in the printout that is, the
    two current tables above it being wavelength-normalized — which is what
    the third header line says and what 0108 shows: its ``NE`` grid asks for
    ``1., 0., 2.`` and the row prints ``1.0000E+00  0.0000E+00  2.0000E+00``
    at 7 MHz, where a normalized column would print 2.3e-2.

    The values are PEAK amplitudes, in the deck's own drive basis.  EZNEC
    writes ``EX 4,1,-1,0,1.414214,0.`` for what its own dialog calls 1 A, so
    the whole printout is √2 above the RMS numbers the GUI displays: 0107
    prints ``6.6673E+02`` V/m where EZNEC showed 471.465 V/m RMS, and
    666.73/471.465 = 1.41417.  Nothing here scales anything — the ratio is
    the deck's, not the engine's, and a served run inherits it by solving
    the drive the deck wrote.
    """

    point: tuple[float, float, float]
    magnitudes: tuple[float, float, float]
    phases_deg: tuple[float, float, float]


@dataclass(frozen=True)
class NearFieldBlock:
    """One ``NE``/``NH`` card's answer, and which of the two asked.

    :attr:`magnetic` picks the heading, the component letters and the unit
    word, and nothing else: the two blocks are the same five header lines and
    the same nine columns, measured on 0111 against 0110 (the same deck, the
    same grid, one mnemonic changed).
    """

    rows: tuple[NearFieldRow, ...] = ()
    magnetic: bool = False


# The three environments this arc serves — three names for FOUR ground cards,
# because the finite banner is SHARED by ``GN 0`` and by the bare ``GD``
# MININEC ground (scored matrix, "Probe family 1").  That is the arc's
# standing warning that the banner is not a mode signal, and both rungs have
# now landed under it: rung 2 solves IN the medium, rung 3 only reflects off
# it, and their environment blocks are byte-identical all four lines (0045
# against 0047, gated in ``tests/test_eznec_serve.py``).  A renderer must
# reproduce the shared banner; nothing may ever read it back as a mode.
ENVIRONMENT_FREE_SPACE = "FREE SPACE"
ENVIRONMENT_PERFECT_GROUND = "PERFECT GROUND"
ENVIRONMENT_FINITE_GROUND = "FINITE GROUND.  SOMMERFELD SOLUTION"


@dataclass(frozen=True)
class GroundMedium:
    """The three medium cells a finite-ground environment block prints.

    Numbers only, εc included: the complex dielectric constant is PHYSICS —
    it needs the frequency, which this module does not have and does not want
    — so it is computed by whoever solves the deck and carried here, exactly
    as a current's magnitude is.  (:mod:`._serve` measures the engine's own
    folding constant off the printed cell; see its
    ``EPSC_CONDUCTIVITY_FACTOR``.)
    """

    eps_r: float
    sigma: float
    eps_c: complex


@dataclass(frozen=True)
class RunPhases:
    """One run's phase lines under MATRIX TIMING, printed only under
    MOMWIRE_TIMES (:mod:`momwire._times`): the ground tables counted since
    the previous run and how they were obtained, the fill's and the factor's
    threads, and the run's own readouts."""

    ground_seconds: float = 0.0
    ground_built: int = 0
    ground_disk: int = 0
    ground_blended: int = 0
    fill_threads: int = 0
    factor_threads: int = 0
    solution_seconds: float = 0.0
    rp_seconds: float = 0.0
    near_seconds: float = 0.0


@dataclass(frozen=True)
class RunData:
    """Everything a full printout needs that the deck does not already say.

    U4 builds one of these from a solve; the round-trip gate builds one by
    reading a captured printout.  Both hand it to :func:`render_printout`
    unchanged — that symmetry is what makes the gate a gate.
    """

    # -- the geometry summary, as its four inconsistently spaced labels ----
    node_count: int = 0
    wire_element_count: int = 0
    patch_element_count: int = 0
    unknown_count: int = 0
    # One line per card the serve split at z = 0 (momwire#1281), printed under
    # the geometry echo.  The engine prints nothing there because it does not
    # split, so a captured printout reads back with none.
    split_notes: tuple[str, ...] = ()
    # The ``Reflection symmetry`` block a GX deck prints under the counts
    # (momwire#1669): sections, basis functions per section, non-symmetric
    # basis functions -- see `momwire.deck._nec5.Nec5Symmetry`.
    symmetry: tuple[int, int, int] | None = None
    # False under PT -1 (momwire#1669), which drops the Wire Currents table
    # and nothing else.
    print_currents: bool = True
    # -- the operating point -----------------------------------------------
    frequency_mhz: float = 0.0
    wavelength_m: float = 0.0
    environment: str = ENVIRONMENT_FREE_SPACE
    # The medium under a finite-ground environment, and ``None`` under the two
    # that have none.  It is what picks the environment block's LAYOUT: the
    # two bannerless environments print their name centred, a finite one
    # prints four left-aligned lines (see :func:`_environment`).
    ground: GroundMedium | None = None
    # -- the tables --------------------------------------------------------
    loads: tuple[LoadRow, ...] = ()
    # One table, two row types — an ``NT`` card's admittance matrix and a
    # ``TL`` card's line — and three captured decks (0000, 0023, 0025) write
    # both, under one heading, in one sub-table each.  :func:`_network_data`
    # heads each RUN of same-kind rows, so the order of this tuple IS the
    # order of the sub-tables.
    networks: tuple[NetworkRow | LineRow, ...] = ()
    network_excitation: tuple[PortRow, ...] = ()
    sources: tuple[PortRow, ...] = ()
    currents: tuple[WireCurrentRow, ...] = ()
    charges: tuple[ChargeRow, ...] = ()
    power: PowerBudget | None = None
    # The near-field tables sit BETWEEN the power budget and the patterns, and
    # that placement is the captures' (0107/0108/0110-0113/0115/0022 all print
    # theirs directly under ``EFFICIENCY``) rather than a choice.  See
    # :func:`_near_field` for the one deck shape that would move it and for why
    # no captured deck is that shape.
    near_fields: tuple[NearFieldBlock, ...] = ()
    patterns: tuple[PatternBlock, ...] = ()
    # -- the timings -------------------------------------------------------
    #
    # Real seconds on the captured runs; the byte-gates normalize these lines
    # away (manifest ``normalizations``) because a timing is a property of
    # the machine, not of the answer.  Default 0.0 so a caller that does not
    # care prints the same zeros the fastest captures did.
    fill_seconds: float = 0.0
    factor_seconds: float = 0.0
    run_seconds: float = 0.0
    # MOMWIRE_TIMES only (None otherwise, and then nothing is printed)
    phases: RunPhases | None = None


# ==========================================================================
# the printout, section by section
# ==========================================================================
#
# Fortran field widths throughout.  Python's ``E`` format matches Fortran's
# ``1PE`` editing (one digit before the point, two exponent digits at these
# magnitudes), which is what every captured column uses; plain Fortran ``E``
# editing would print ``0.10000E+01`` and does not appear anywhere in the
# corpus.

_STRUCTURE_HEADING = " " * 33 + "- - - STRUCTURE SPECIFICATION - - -"
_COORDINATE_NOTE: tuple[str, ...] = (
    " " * 37 + "COORDINATES MUST BE INPUT IN",
    " " * 37 + "METERS OR BE SCALED TO METERS",
    " " * 37 + "BEFORE STRUCTURE INPUT IS ENDED",
)
_MODEL_COMMANDS = " Model definition commands:"

# Printed between the GE echo and the counts when GE asks for a ground plane,
# by GE's sign, as the NEC-4 printout has it (`_nec4_printout`): GE 1 prints
# the whole note (0019/0043/0044, ``GE 1,-1``), GE -1 its first line and the
# blank after it alone (the licensed GE -1 captures under
# ``tests/fixtures/eznec_split_1281/`` and ``eznec_fr_step_1508/*.ge-1.out``),
# and GE 0 nothing.
_GROUND_PLANE_NOTE: tuple[str, ...] = (
    "   GROUND PLANE SPECIFIED.",
    "",
    "   WHERE WIRE ENDS TOUCH GROUND, CURRENT WILL BE INTERPOLATED TO IMAGE IN"
    " GROUND PLANE.",
    "",
    "",
)

# The counts block.  The ragged spacing before the colons is the engine's,
# not a transcription slip: "nodes" has a space before its colon, "patch
# elements" does not, and "unknowns" has lost the "of" entirely.
_COUNT_LABELS: tuple[str, ...] = (
    " Number of nodes :",
    " Number of wire elements :",
    " Number of patch elements:",
    " Number unknowns:",
)

_CARD_ECHO_PREFIX = " ***** INPUT LINE"

_FREQUENCY_HEADING = " " * 33 + "- - - - - - FREQUENCY - - - - - -"
_ENVIRONMENT_HEADING = " " * 34 + "- - - ANTENNA ENVIRONMENT - - -"

# Both observed bannerless environment names sit centred on the same column
# (44 blanks before ``FREE SPACE``, 42 before ``PERFECT GROUND``).  Centring
# in a 98-column field reproduces both; a 99-column field would too, and no
# odd-length banner has been captured to tell them apart.
_ENVIRONMENT_WIDTH = 98

# The finite-ground block is NOT centred — all four of its lines start in
# column 41 (0021/0022/0047/0048, measured), and centring the 35-character
# banner in the 98-column field above would start it in column 32.  Two
# different formats, so two different constants.
_MEDIUM_INDENT = " " * 40

_LOADING_HEADING = " " * 31 + "- - - STRUCTURE IMPEDANCE LOADING - - -"
_NOT_LOADED = " " * 35 + "THIS STRUCTURE IS NOT LOADED"
_LOADING_COLUMNS: tuple[str, ...] = (
    "       LOCATION          RESISTANCE   INDUCTANCE  CAPACITANCE       "
    "IMPEDANCE (OHMS)     CONDUCTIVITY    TYPE",
    "    ITAG FROM THRU          OHMS        HENRYS       FARADS        "
    "REAL      IMAGINARY    MHOS/METER",
)

# ALLOCATE CM is the one result line with nothing in front of it — every
# other line in the printout is indented at least one column — and the only
# integer in it is the matrix's element count: 100 = 10², 169 = 13²,
# 784 = 28², 8100 = 90² on the ten captures the rule came off, and it holds
# on all fifty-seven since — fourteen distinct unknown counts from 10 to 90,
# i.e. unknowns squared every time.  Rendered from the unknown count so the
# identity cannot drift.
_ALLOCATE_LABEL = "ALLOCATE CM:"

_TIMING_HEADING = " " * 32 + "- - - MATRIX TIMING - - -"
_NETWORK_HEADING = " " * 44 + "- - - NETWORK DATA - - -"
_NETWORK_COLUMNS: tuple[str, ...] = (
    "      - FROM -    - TO -                          -  -  ADMITTANCE "
    "MATRIX ELEMENTS (MHOS)  -  -",
    "      TAG   SEG.   TAG  SEG.             (ONE,ONE)                   "
    "(ONE,TWO)                   (TWO,TWO)",
    "      NO.   NO.   NO.   NO.        REAL          IMAG.         REAL   "
    "       IMAG.         REAL          IMAG.",
)
# The ``TL`` form of the same table (0027, 0028, and #504 U3's fourteen more).
# Note the first heading row
# spells ``SEG.`` with one space less than the ``NT`` form does — the two
# headers were written separately in the engine and this transcription keeps
# both as they came, and 0000/0023/0025 print them eight lines apart under one
# heading, which is where that difference stops being a transcription worry and
# becomes a byte the mixed-table gate compares.
_LINE_COLUMNS: tuple[str, ...] = (
    "      - FROM -    - TO -           TRANSMISSION LINE               "
    "-  -  SHUNT ADMITTANCES (MHOS)  -  -              LINE",
    "      TAG  SEG.   TAG  SEG.      IMPEDANCE      LENGTH            "
    "- END ONE -                 - END TWO -            TYPE",
    "      NO.   NO.   NO.   NO.         OHMS        METERS         REAL   "
    "       IMAG.         REAL          IMAG.",
)
_NETWORK_EXCITATION_HEADING = (
    " " * 27 + "- - - STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS - - -"
)
_ANTENNA_INPUT_HEADING = " " * 42 + "- - - ANTENNA INPUT PARAMETERS - - -"
_PORT_COLUMNS: tuple[str, ...] = (
    "   TAG   SEG.    VOLTAGE (VOLTS)         CURRENT (AMPS)         "
    "IMPEDANCE (OHMS)        ADMITTANCE (MHOS)      POWER",
    "   NO.   NO.    REAL        IMAG.       REAL        IMAG.       REAL"
    "        IMAG.       REAL        IMAG.     (WATTS)",
)

# Mixed case, both of them, and differently indented notes underneath — the
# case is why the scored matrix's first pass missed the charge block.
_CURRENTS_HEADING = " " * 39 + "- - - Wire Currents - - -"
_CURRENTS_NOTE = " " * 29 + "Lengths normalized by wavelength (or 2.*pi/CABS(k))"
_CURRENTS_COLUMNS: tuple[str, ...] = (
    "  Elem.  Tag            Coord. of seg. center          Seg.            "
    "- - - Current (Amps) - - -",
    "   No.   No.     X            Y            Z           Length       "
    "Real         Imag.        Mag.         Phase",
)
_CHARGES_HEADING = " " * 29 + "- - - Wire Charge Densities - - -"
_CHARGES_NOTE = " " * 21 + "Lengths normalized by wavelength (or 2.*pi/CABS(k))"
_CHARGES_COLUMNS: tuple[str, ...] = (
    "  ELEM.  TAG          Coord. of Seg. Center           Seg.        "
    "Charge Density (C/m)",
    "   No.   No.     X            Y            Z          Length        "
    "Mag.         Phase",
)

_POWER_HEADING = " " * 40 + "- - - POWER BUDGET - - -"
_POWER_INDENT = " " * 43
_POWER_LABEL_WIDTH = 14

_NEAR_HEADING = " " * 38 + "- - - NEAR {kind} FIELDS - - -"
# The two header lines that do not move, and the third one built beside them.
# Every column edge below was read off the captures with the renderer's own
# table nowhere in sight: the location cells end at 14/26/38, the magnitude
# cells at 53/76/99 and the phase cells at 62/85/108, on all seven captured
# tables and on both mnemonics.
_NEAR_COLUMNS: tuple[str, str] = (
    "              -  LOCATION  -                     -  {c}X  -"
    "               -  {c}Y  -               -  {c}Z  -",
    "        X           Y           Z           MAGNITUDE   PHASE"
    "      MAGNITUDE   PHASE      MAGNITUDE   PHASE",
)
_NEAR_METERS = "      METERS      METERS      METERS"
# The unit word is RIGHT-justified and the two mnemonics' words are different
# lengths, which is the whole of the difference between 0115's third header
# line and 0111's: ``VOLTS/M`` in 16/13/13 and ``AMPS/M`` in the same fields,
# one space further right.
_NEAR_UNIT_WIDTHS = (16, 13, 13)
_NEAR_DEGREES_WIDTH = 10

_PATTERN_HEADING = " " * 48 + "- - - RADIATION PATTERNS - - -"
_PATTERN_COLUMNS: tuple[str, ...] = (
    "  - - ANGLES - -          - POWER GAINS -        - - - POLARIZATION "
    "- - -    - - - E(THETA) - - -    - - - E(PHI) - - -",
    "  THETA     PHI        VERT.   HOR.    TOTAL      AXIAL     TILT   "
    "SENSE     MAGNITUDE    PHASE      MAGNITUDE    PHASE ",
    " DEGREES  DEGREES       DB      DB      DB        RATIO     DEG.       "
    "        VOLTS     DEGREES       VOLTS     DEGREES",
)
# The range form (momwire#1230), captured off the licensed engine with
# RFLD = 1000: the unit becomes ``VOLTS/M`` one column wider, which eats a
# space on each side, and the line keeps its length.
_PATTERN_RANGE_UNITS = (
    " DEGREES  DEGREES       DB      DB      DB        RATIO     DEG.       "
    "       VOLTS/M    DEGREES      VOLTS/M    DEGREES"
)
_PATTERN_RANGE_INDENT = " " * 54
_SENSE_WIDTH = 6

# The NORMALIZED GAIN table (XNDA's N digit), read off licensed x13
# printouts (tests/fixtures/rp_normalized_gain/): four blank lines after the
# pattern, this heading, the gain's name right-aligned to column 53, the
# factor in dB, and three column groups whatever the cell count. The cells
# fill the groups column by column, the first ``n % 3`` groups one cell
# longer (28 cells print 10 / 9 / 9, 2701 print 901 / 900 / 900).
_NORMALIZED_HEADING = " " * 37 + "- - - - NORMALIZED GAIN - - - -"
_NORMALIZED_KINDS = {
    1: "MAJOR AXIS GAIN",
    2: "MINOR AXIS GAIN",
    3: "VERTICAL GAIN",
    4: "HORIZONTAL GAIN",
    5: "TOTAL GAIN",
}
_NORMALIZED_COLUMNS: tuple[str, ...] = (
    "    - - ANGLES - -      GAIN           - - ANGLES - -      GAIN"
    "           - - ANGLES - -      GAIN",
    "    THETA     PHI        DB            THETA     PHI        DB"
    "            THETA     PHI        DB",
    "   DEGREES  DEGREES                   DEGREES  DEGREES"
    "                   DEGREES  DEGREES",
)
_NORMALIZED_GROUPS = 3
_NORMALIZED_LEAD = 4
_NORMALIZED_CELL = "%10.2f%9.2f%10.2f"
_NORMALIZED_SEPARATOR = " " * 6

_RUN_TIME_LABEL = " RUN TIME ="

# Blank runs between sections.  Three after almost everything; FIVE after a
# radiation pattern (0010 and 0044 both leave six blank lines before the EN
# echo, against four in the patternless 0019/0014, and the echo itself owns
# one of them).
_SECTION_GAP = 3
_PATTERN_GAP = 5
_STRUCTURE_GAP = 4


def _e(value: float, width: int, digits: int) -> str:
    """One ``1PEw.d`` cell.  Python's ``E`` format is that format, byte for byte."""
    return f"{value:{width}.{digits}E}"


def _e_nan(value: float, width: int, digits: int) -> str:
    """:func:`_e`, with a NaN as x13 prints one (``NaN``, right-aligned):
    the average gain over a zero step (``tests/fixtures/rp_average_quadrature``)."""
    if math.isnan(value):
        return "NaN".rjust(width)
    return _e(value, width, digits)


def _e_fortran(value: float, width: int, digits: int) -> str:
    """A ``1PEw.d`` cell as Fortran writes it for a THREE-digit exponent:
    the ``E`` is dropped to keep the width (``1.75281-107``, captured on the
    range form's LOWER MEDIUM line). Two-digit exponents are `_e`'s."""
    text = f"{value:.{digits}E}"
    mantissa, exponent = text.split("E")
    if abs(int(exponent)) >= 100:
        text = mantissa + exponent
    return text.rjust(width)


def _blank(count: int) -> list[str]:
    return [""] * count


def _post_ge_cards(deck_text: str) -> list[Card]:
    """Every card after ``GE``, re-tokenized from the deck's own lines.

    Deliberately NOT read off :class:`~momwire.deck._nec5.Nec5Deck`: the
    model normalizes as it parses (a zero ``RP`` count becomes 1, a node
    address becomes a decoded index) and the echo has to reproduce what was
    READ, field for field.  The echo is a card image, so it comes from the
    card image.
    """
    cards: list[Card] = []
    seen_ge = False
    for line in deck_text.splitlines():
        card = parse_card(line)
        if card is None:
            continue
        if not seen_ge:
            seen_ge = card.mnemonic == "GE"
            continue
        cards.append(card)
        if card.mnemonic == "EN":
            break
    return cards


def execution_groups(cards: list[Card]) -> tuple[list[list[int]], list[int]]:
    """The runs a deck's post-``GE`` cards execute, as the licensed NEC-5
    executes them (momwire 0.79.2, probed black-box): ``(groups, tail)``,
    each group the indices of the cards echoed with it, ``tail`` the cards
    echoed after the last (a no-op ``XQ``), the terminator excluded.

    The deck is a program read top to bottom. An ``RP`` runs on the spot,
    always; an ``XQ`` runs when something changed since the last run, and is
    otherwise a no-op echoed with what follows. An ``NE`` / ``NH`` runs on the
    spot too when nothing changed since the last run -- it reads the
    solution standing (momwire#1579: Ward AE6TY's ``RP .. NE .. XQ`` per
    excitation, the NE printed after the pattern) -- and is otherwise a
    request the next run answers. Every other card is a change. Each run
    takes the ``FR`` in force when it runs."""
    groups: list[list[int]] = []
    pending: list[int] = []
    changed = True
    for k, card in enumerate(cards):
        if card.mnemonic in _STRUCTURE_TERMINATORS:
            break
        pending.append(k)
        m = card.mnemonic
        if (
            m == "RP"
            or (m == "XQ" and changed)
            or (m in ("NE", "NH") and not changed and groups)
        ):
            groups.append(pending)
            pending = []
            changed = False
        elif m not in ("XQ", "NE", "NH"):
            changed = True
    return groups, pending


# The deck's post-``GE`` card images, for a caller outside this module that
# has to read the deck the way its echo does (momwire#1508's stepping rules).
post_ge_cards = _post_ge_cards


def _card_echo(index: int, card: Card) -> str:
    """``***** INPUT LINE  n  XX`` — four integer fields, then six reals.

    Widths are the captures': the line number is I3, the first integer field
    I4 and the other three I5, then 6E13.5.  Six, not ten: 0012's ``NT`` echo
    is 121 columns wide, which is exactly four integers and six reals, and
    every ten-field card in the corpus (``NT``, ``TL``, ``NE``) puts its
    remaining fields in those six reals.
    """
    ints = "".join(f"{card.i(k):{4 if k == 0 else 5}d}" for k in range(4))
    reals = "".join(_e(card.f(4 + k), 13, 5) for k in range(6))
    line = f"{_CARD_ECHO_PREFIX}{index:3d}  {card.mnemonic}{ints}{reals}"
    if card.trailer is not None:
        # A `GN` carrying its Sommerfeld-table file name (momwire#1084)
        # echoes on a continuation line: the seventh real, then the name as
        # A40 (captured off SimNEC's `GN 2 .. NOFILE`, momwire#1237).
        line += "\n" + " " * 43 + _e(card.f(10), 13, 5) + "  " + card.trailer.ljust(40)
    return line


def _structure_specification(deck: Nec5Deck, data: RunData) -> list[str]:
    """The heading, the geometry echo, and the four counts.

    Geometry echoes come from the deck's own ``GW``/``GE`` cards and use
    their own widths — ``GW`` prints I5 then I6 then 7E13.5, ``GE`` prints
    two I5 fields — which is a different card echo from the one every
    post-``GE`` card gets, and is why they are rendered here rather than
    through :func:`_card_echo`.
    """
    lines = [_STRUCTURE_HEADING, "", *_COORDINATE_NOTE, "", _MODEL_COMMANDS, ""]
    if deck.geometry_cards:
        for card in deck.geometry_cards:
            lines += _geometry_echo(card)
    else:
        # A deck built without its cards (a test's hand-made model) echoes
        # its wires, which for a GW-only deck is the same text.
        for wire in deck.wires:
            coordinates = "".join(
                _e(v, 13, 5) for v in (*wire.end1, *wire.end2, wire.radius)
            )
            lines.append(f" GW{wire.tag:5d}{wire.segment_count:6d}{coordinates}")
    lines.append(f" GE{deck.ge_flag:5d}{deck.ge_second:5d}")
    lines.append("")
    if deck.ge_flag > 0:
        lines += _GROUND_PLANE_NOTE
    elif deck.ge_flag != 0:
        lines += _GROUND_PLANE_NOTE[:2]
    if data.split_notes:
        lines += [*data.split_notes, ""]
    counts = (
        data.node_count,
        data.wire_element_count,
        data.patch_element_count,
        data.unknown_count,
    )
    lines += [
        f"{label}{count:6d}" for label, count in zip(_COUNT_LABELS, counts, strict=True)
    ]
    if data.symmetry is not None:
        sections, per_section, non_symmetric = data.symmetry
        lines += [
            "",
            "Reflection symmetry",
            f"Number of symmetric sections:{sections:5d}",
            f"Number of basis functions in a sym. section:{per_section:5d}",
            f"Number of non-symmetric basis functions:{non_symmetric:5d}",
        ]
    return lines


def _geometry_echo(card: Card) -> list[str]:
    """One geometry card as the STRUCTURE SPECIFICATION block echoes it.

    Each layout is the licensed engine's (momwire#1669, black box on
    nec5cl-simd-d0c1383): the mnemonic, then I5 and I6 for every card but
    ``GM`` (two I5), then the card's reals as E13.5 -- seven for ``GW``, four
    for ``GA``, six for ``GH``, six for ``GM``, one for ``GS`` and none for
    ``GX``.  ``GH`` closes with an I4 that prints 0 whatever the card carries
    there, and a second line, its chords' total length; ``GM`` with ``ITS``
    as I5 and three I5 zeros.  ``CW`` prints its seven reals, ``ICAT`` as I4
    and ``RHM``/``ZM``, then a second line with the curve's length and a
    "Total segment length" that NEC-5 prints as zero (probes c1-c5,
    momwire#1697).
    """
    m, i0, i1 = card.mnemonic, card.i(0), card.i(1)
    if m == "CW":
        values = "".join(_e(card.f(2 + k), 13, 5) for k in range(7))
        return [
            f" CW{i0:5d}{i1:6d}{values}{card.i(9):4d}"
            + _e(card.f(10), 13, 5)
            + _e(card.f(11), 13, 5),
            " " * 10
            + "Catenary length ="
            + _e(catenary_length(card), 12, 5)
            + "    Total segment length ="
            + _e(0.0, 12, 5),
        ]
    reals = {"GW": 7, "GA": 4, "GH": 6, "GM": 6, "GS": 1, "GX": 0, "TL": 1}[m]
    values = "".join(_e(card.f(2 + k), 13, 5) for k in range(reals))
    if m == "GM":
        its = int(card.f(8) + 0.5)
        return [f" GM{i0:5d}{i1:5d}{values}{its:5d}" + "    0" * 3]
    line = f" {m}{i0:5d}{i1:6d}{values}"
    if m != "GH":
        return [line]
    nodes = helix_vertices(card)
    length = sum(math.dist(a, b) for a, b in zip(nodes[:-1], nodes[1:], strict=True))
    return [
        line + "   0",
        " " * 10 + "TOTAL LENGTH OF WIRE IN THE SPIRAL =" + _e(length, 13, 5),
    ]


def _frequency(data: RunData) -> list[str]:
    return [
        _FREQUENCY_HEADING,
        "",
        " " * 36 + "FREQUENCY=" + _e(data.frequency_mhz, 11, 4) + " MHZ",
        " " * 36 + "WAVELENGTH=" + _e(data.wavelength_m, 11, 4) + " METERS",
    ]


def _environment(data: RunData) -> list[str]:
    """The heading, one blank, and the environment — in one of its two forms.

    ONE blank under the heading in both, which is the reading the captures
    force once the ``SOMMPD.NEX`` cache blocks are taken out of them.  A
    finite-ground capture appears to carry two (0047 lines 71-72), but each
    cache block prints its OWN leading blank and there are two blocks in a
    two-frequency run — where the count would otherwise have to be three.
    Dropping "a blank and the cache lines that follow it" leaves every
    captured environment block with exactly one blank under its heading, which
    is also what ``FREE SPACE`` and ``PERFECT GROUND`` print.  The seam emits
    no cache block at all: it never reads and never writes that file.

    The three medium cells are the captures' own formats, measured against the
    linux oracle across four media (ε 1.5/5/13/80/100, σ 1.234E-6 to 12.345):
    ``F7.3`` for the relative constant (``100.000`` fills the field and
    ``  5.000`` pads it), ``E10.3`` for the conductivity, and two glued
    ``E12.5`` cells for the complex constant — whose imaginary part carries no
    ``j`` and wears its sign against the mantissa.
    """
    if data.ground is None:
        return [
            _ENVIRONMENT_HEADING,
            "",
            data.environment.center(_ENVIRONMENT_WIDTH).rstrip(),
        ]
    medium = data.ground
    return [
        _ENVIRONMENT_HEADING,
        "",
        _MEDIUM_INDENT + data.environment,
        _MEDIUM_INDENT + f"RELATIVE DIELECTRIC CONST.={medium.eps_r:7.3f}",
        _MEDIUM_INDENT + f"CONDUCTIVITY={medium.sigma:10.3E} MHOS/METER",
        _MEDIUM_INDENT
        + "COMPLEX DIELECTRIC CONSTANT="
        + _e(medium.eps_c.real, 12, 5)
        + _e(medium.eps_c.imag, 12, 5),
    ]


def _loading(data: RunData, *, allocate: bool = True) -> list[str]:
    """The loading table, or the one line that says there is none.

    ``ALLOCATE CM:`` follows immediately, with no blank line between — it is
    printed by whatever allocates the matrix rather than by this section, and
    lands here in all fifty-seven captures.  A stepping ``FR`` allocates once,
    so only its first frequency prints the line (``allocate=False`` for the
    rest; momwire#1508's probes).
    """
    lines = [_LOADING_HEADING, ""]
    if not data.loads:
        lines.append(_NOT_LOADED)
    else:
        lines += ["", *_LOADING_COLUMNS, ""]
        lines += [_load_row(row) for row in data.loads]
    if allocate:
        lines.append(f"{_ALLOCATE_LABEL}{data.unknown_count**2:15d}")
    return lines


def _load_row(row: LoadRow) -> str:
    """One loading row, laid out as a canvas because most of it is blank.

    Measured on 0012: the three integers end in columns 8/13/18, the
    impedance's REAL cell is an E11.4 ending in column 73, and the type text
    starts in column 102 and is blank-padded to 16 (``FIXED IMPEDANCE `` —
    the trailing blank is real).

    The IMAGINARY cell's right edge was INFERRED (two columns past its own
    header) until momwire#1085's probe carried the first NONZERO ``LD 4``
    reactance ever run through our licensed materials
    (``tests/fixtures/eznec_ld01_1085/synthetic_ld01.out``) and corrected it:
    the cell ends at column 86, not 88 — two columns past where REAL's OWN
    cell ends (73), not two past ``IMAGINARY``'s header word.

    ITAG (:attr:`LoadRow.tag`) prints BLANK rather than ``0`` for the
    whole-structure spelling — the one case this dialect ever reads a card
    addressing tag 0 — which never happens on the ``LD 4`` shape, whose tag
    is always a real declared wire.

    The WIRE (material-property) shape (momwire#1082) is a DIFFERENT write
    statement, not the same canvas with two cells substituted: verified
    against our licensed materials on a synthesized deck (no capture carries
    one), the conductivity cell ends TWO columns past its own header —
    ``MHOS/METER`` ends at 97, so 99 — which sits well short of where the
    fixed-impedance canvas puts its IMAGINARY cell, and the TYPE text
    (``WIRE``) starts at column 104 rather than 102 and is NOT blank-padded
    to 16: the measured row ends two columns past ``WIRE`` itself, at 110,
    not at 118.

    The SERIES/PARALLEL shape (momwire#1085) shares the WIRE row's 110-wide
    canvas (no IMPEDANCE (OHMS) cells), verified against our licensed
    materials on a synthesized deck (``tests/fixtures/eznec_ld01_1085/``):
    RESISTANCE / INDUCTANCE / CAPACITANCE are E11.4 cells ending at columns
    34/47/60, and the TYPE text is its keyword CENTRED in an 8-column field
    ending at 110 — ``"SERIES".center(8)`` and ``"PARALLEL".center(8)``
    reproduce both measured rows byte for byte, including the WIRE row's own
    ``place_wire(row.kind, 108)`` as the width-4 case of the same rule
    (``"WIRE".center(8)`` ending at 110 places the word at 104:108).

    The PER-METRE shape (``LD 2`` / ``LD 3``, momwire#1088) is a third write
    statement again, measured the same way on
    ``tests/fixtures/eznec_ld23_1088/``.  Its three value cells are the
    header's own first three — RESISTANCE, INDUCTANCE, CAPACITANCE — each an
    E11.4 in a 13-wide field, ending in columns 34, 47 and 60; a cell whose
    field the card wrote as zero is BLANK, not a printed zero.  The TYPE text
    sits in a 20-column field ending at 122, which reproduces both observed
    spellings exactly: ``PARALLEL (PER METER)`` fills it, and
    ``SERIES (PER METER)`` lands one column in with one blank left over at
    the end.
    """
    if row.kind in (
        "SERIES",
        "PARALLEL",
        "SERIES (PER METER)",
        "PARALLEL (PER METER)",
    ):
        per_metre = row.kind.endswith("(PER METER)")
        canvas = [" "] * (122 if per_metre else 110)

        def place_rlc(text: str, end: int) -> None:
            canvas[end - len(text) : end] = list(text)

        if row.tag != 0:
            place_rlc(f"{row.tag:d}", 8)
        place_rlc(f"{row.node_from:d}", 13)
        place_rlc(f"{row.node_thru:d}", 18)
        # A zero field prints BLANK on both shapes (momwire#1085 passes None
        # for it, momwire#1088 passes the written 0.0; either lands here).
        for value, end in (
            (row.resistance, 34),
            (row.inductance, 47),
            (row.capacitance, 60),
        ):
            if value:
                place_rlc(_e(value, 11, 4), end)
        if per_metre:
            place_rlc(row.kind.center(20), 122)
        else:
            place_rlc(row.kind.center(8), 110)
        return "".join(canvas)

    if row.conductivity is not None:
        canvas = [" "] * 110

        def place_wire(text: str, end: int) -> None:
            canvas[end - len(text) : end] = list(text)

        if row.tag != 0:
            place_wire(f"{row.tag:d}", 8)
        place_wire(f"{row.node_from:d}", 13)
        place_wire(f"{row.node_thru:d}", 18)
        place_wire(_e(row.conductivity, 11, 4), 99)
        place_wire(row.kind, 108)
        return "".join(canvas)

    canvas = [" "] * 118

    def place(text: str, end: int) -> None:
        canvas[end - len(text) : end] = list(text)

    place(f"{row.tag:d}", 8)
    place(f"{row.node_from:d}", 13)
    place(f"{row.node_thru:d}", 18)
    place(_e(row.resistance, 11, 4), 73)
    if row.reactance is not None:
        place(_e(row.reactance, 11, 4), 86)
    place(row.kind.ljust(16), 118)
    return "".join(canvas)


def _timing(data: RunData) -> list[str]:
    lines = [
        _TIMING_HEADING,
        "",
        " " * 24
        + f"FILL={data.fill_seconds:9.3f}"
        + f" SEC.,  FACTOR={data.factor_seconds:9.3f} SEC.",
    ]
    if data.phases is not None:
        lines += _phase_lines(data, data.phases)
    return lines


def _phase_lines(data: RunData, ph: RunPhases) -> list[str]:
    """MOMWIRE_TIMES: the run's phases, as the licensed engine's timed build
    prints its own (the standalone executables print the same text)."""
    pad = " " * 24

    def ms(seconds: float) -> int:
        return round(seconds * 1e3)

    return [
        pad
        + f"GROUND TABLES={ph.ground_seconds:9.3f} SEC.  (BUILT {ph.ground_built}, "
        + f"FROM DISK CACHE {ph.ground_disk}, ANCHOR-BLENDED {ph.ground_blended})",
        pad
        + f"FILL: {ms(data.fill_seconds)} msec ({ph.fill_threads} threads) "
        + f"FACTOR: {ms(data.factor_seconds)} msec ({ph.factor_threads} threads)",
        pad + f"SOLUTION (PORTS+CURRENTS+POWER)={ph.solution_seconds:9.3f} SEC.",
        pad + f"RADIATED FIELD (RP)={ph.rp_seconds:9.3f} SEC.",
        pad + f"NEAR FIELD (NE/NH)={ph.near_seconds:9.3f} SEC.",
    ]


def _times_environment() -> list[str]:
    """MOMWIRE_TIMES only: the environment in effect, at the top of the
    printout (the standalone executables print the same text); nothing when
    it is off."""
    from ... import _somm_disk_cache, _sommerfeld_below, _times

    if _times.current() is None:
        return []

    def var(name: str) -> str:
        return f"  {name} = {os.environ.get(name) or '(NOT SET)'}"

    cache = str(_somm_disk_cache.cache_dir()) if _somm_disk_cache.enabled() else "OFF"
    return [
        " " * 30 + "- - - MOMWIRE_TIMES ENVIRONMENT - - -",
        "",
        var("MOMWIRE_THREADS"),
        var("OMP_NUM_THREADS"),
        var("OPENBLAS_NUM_THREADS"),
        f"  THREADS = {_times.fill_threads()} (FILL), {_times.factor_threads()} (FACTOR)",
        f"  VARIANT = {_accelerator_variant()}",
        f"  MOMWIRE_BELOW_ANCHORS = {_sommerfeld_below.anchor_mode()}",
        f"  GROUND TABLE CACHE = {cache}",
        *_blank(_SECTION_GAP),
    ]


def port_cells(row: PortRow) -> tuple[float, ...]:
    """The nine numeric cells of a port row, in column order — V, I, Z, Y
    as real/imaginary pairs, then the power.  Both EZNEC slots print these
    nine; only the widths and the leading integer columns differ."""
    return (
        row.voltage.real,
        row.voltage.imag,
        row.current.real,
        row.current.imag,
        row.impedance.real,
        row.impedance.imag,
        row.admittance.real,
        row.admittance.imag,
        row.power,
    )


def _port_row(row: PortRow) -> str:
    """A row of either port table: I4, I6, I2, then nine E12.4 cells."""
    return f"{row.tag:4d}{row.segment:6d}{row.end_index:2d}" + "".join(
        _e(value, 12, 4) for value in port_cells(row)
    )


def _network_row(row: NetworkRow | LineRow) -> str:
    """One ``NETWORK DATA`` row, either form.

    I9 then three I6, then ONE blank column, then six E14.4 cells: the gap
    between the addresses and the payload is a column wider than the gaps
    inside it (0012, where ``13`` ends in column 27 and the first admittance
    in column 42, against 14 for every cell after it).  Both forms share every
    one of those widths — the ``TL`` form adds a three-space gap and its line
    type, and nothing else (0027 against 0012, column for column).
    """
    if isinstance(row, LineRow):
        cells = (
            row.z0,
            row.length_m,
            row.shunt_a.real,
            row.shunt_a.imag,
            row.shunt_b.real,
            row.shunt_b.imag,
        )
        tail = "   " + row.line_type
    else:
        cells = (
            row.y11.real,
            row.y11.imag,
            row.y12.real,
            row.y12.imag,
            row.y22.real,
            row.y22.imag,
        )
        tail = ""
    return (
        f"{row.tag_from:9d}{row.segment_from:6d}"
        f"{row.tag_to:6d}{row.segment_to:6d} "
        + "".join(_e(value, 14, 4) for value in cells)
        + tail
    )


def _network_data(data: RunData) -> list[str]:
    """The table: one heading, and one sub-table per RUN of same-kind rows.

    ONE ``- - - NETWORK DATA - - -`` heading covers the whole thing, however
    many card kinds are under it, and each run of rows carries its own column
    header block; consecutive sub-tables are separated by a single blank line.
    Measured on the corpus's three mixed decks (0000, 0023, 0025), whose
    printouts land the ``TL`` block, one blank, and then the ``NT`` block —
    0000's two lines and one network, 0023's four and one, 0025's four and
    three.  A single-kind table is the same rule with one run, which is why the
    twenty-one single-kind captures come through this unchanged.

    Grouping by RUN rather than by kind is the reading with the least invented
    in it.  Both models that fit the captures — "the engine sorts the table by
    card kind" and "the engine prints cards in order and re-heads whenever the
    kind changes" — agree on every observed table, because every captured deck
    writes all of its ``TL`` cards before any of its ``NT`` cards; runs is what
    they have in common.  Where they part company, on a deck that interleaves,
    :mod:`._serve` refuses rather than pick one.
    """
    lines = [_NETWORK_HEADING, ""]
    for index, run in enumerate(_network_runs(data.networks)):
        if index:
            lines.append("")
        columns = _LINE_COLUMNS if isinstance(run[0], LineRow) else _NETWORK_COLUMNS
        lines += [*columns, *(_network_row(row) for row in run)]
    return lines


def _network_runs(
    rows: tuple[NetworkRow | LineRow, ...],
) -> list[list[NetworkRow | LineRow]]:
    """``rows`` split into maximal runs of one row type, order preserved."""
    runs: list[list[NetworkRow | LineRow]] = []
    for row in rows:
        if not runs or type(runs[-1][0]) is not type(row):
            runs.append([])
        runs[-1].append(row)
    return runs


# The current and charge rows as one ``%`` template each (momwire#1448), for
# the reason ``_PATTERN_ROW`` gives: ``{element:7d}{tag:5d}``, then ``_e(v, 13,
# 5)`` per value cell, then ``{phase:10.4f}``, byte for byte.
_CURRENT_ROW = "%7d%5d" + "%13.5E" * 7 + "%10.4f"
_CHARGE_ROW = "%7d%5d" + "%13.5E" * 5 + "%10.4f"


def _currents(data: RunData) -> list[str]:
    lines = [_CURRENTS_HEADING, "", _CURRENTS_NOTE, "", *_CURRENTS_COLUMNS]
    lines += [
        _CURRENT_ROW
        % (
            row.element,
            row.tag,
            *row.center,
            row.length,
            row.real,
            row.imag,
            row.magnitude,
            row.phase_deg,
        )
        for row in data.currents
    ]
    return lines


def _charges(data: RunData) -> list[str]:
    lines = [_CHARGES_HEADING, "", _CHARGES_NOTE, "", *_CHARGES_COLUMNS]
    lines += [
        _CHARGE_ROW
        % (row.element, row.tag, *row.center, row.length, row.magnitude, row.phase_deg)
        for row in data.charges
    ]
    return lines


def _power_budget(power: PowerBudget) -> list[str]:
    def watts(label: str, value: float) -> str:
        return (
            _POWER_INDENT
            + label.ljust(_POWER_LABEL_WIDTH)
            + "="
            + _e(value, 11, 4)
            + " WATTS"
        )

    lines = [
        _POWER_HEADING,
        "",
        watts("INPUT POWER", power.input_power),
        watts("RADIATED POWER", power.radiated_power),
        watts("WIRE LOSS", power.wire_loss),
    ]
    if power.network_loss is not None:
        lines.append(watts("NETWORK LOSS", power.network_loss))
    lines.append(
        _POWER_INDENT
        + "EFFICIENCY".ljust(_POWER_LABEL_WIDTH)
        + "="
        + f"{power.efficiency_percent:7.2f}"
        + " PERCENT"
    )
    return lines


def _near_field(block: NearFieldBlock) -> list[str]:
    """One ``NE``/``NH`` answer: a heading, four header lines, a row a point.

    The whole block is the same shape on both mnemonics and the substitutions
    are three: ``ELECTRIC``/``MAGNETIC`` in the heading, ``E``/``H`` on the
    component letters, ``VOLTS/M``/``AMPS/M`` in the units.

    Where it goes in the printout is measured too, and it has one edge this
    renderer does not reach.  Every captured near-field deck asks for ONE
    request card, so the block lands under the power budget and the question
    of order never arises; a deck with TWO request cards echoes each card
    after the first hard against its own block instead of in the header run
    (linux oracle, 2026-08-21: an ``NE``-then-``RP`` deck prints the near
    field, then ``***** INPUT LINE 6 RP``, then the pattern, and the same
    deck with the cards swapped prints them the other way round).  No deck
    EZNEC emits is that shape: across the 80 captures, 47 write exactly one
    request card and the other 33 write NONE (the ``XQ`` half of the Src Dat
    / FF Plot capture pair), and not one writes two.  So the shape is
    recorded here rather than served.

    Stated as "all 62 captures write exactly one request card" until the
    destaling sweep, which was wrong about its own corpus in a way the
    argument survives — the claim that matters is that none writes TWO, and
    a deck writing none never raises the question of order either.
    """
    kind = "MAGNETIC" if block.magnetic else "ELECTRIC"
    letter = "H" if block.magnetic else "E"
    unit = "AMPS/M" if block.magnetic else "VOLTS/M"
    units = _NEAR_METERS + "".join(
        unit.rjust(width) + "DEGREES".rjust(_NEAR_DEGREES_WIDTH)
        for width in _NEAR_UNIT_WIDTHS
    )
    lines = [
        _NEAR_HEADING.format(kind=kind),
        "",
        _NEAR_COLUMNS[0].format(c=letter),
        _NEAR_COLUMNS[1],
        units,
    ]
    for row in block.rows:
        x, y, z = row.point
        cells = "".join(
            _e(magnitude, width, 4) + f"{phase:9.2f}"
            for magnitude, phase, width in zip(
                row.magnitudes, row.phases_deg, (15, 14, 14), strict=True
            )
        )
        lines.append(_e(x, 14, 4) + _e(y, 12, 4) + _e(z, 12, 4) + cells)
    return lines


# One pattern row as ONE printf template (momwire#1448): the columns are
# ``{theta:8.2f}{phi:9.2f}{vert:11.2f}{hor:8.2f}{total:8.2f}{axial:11.5f}
# {tilt:9.2f}``, two blanks, the sense left-justified to its width, then
# ``_e(|E_theta|, 15, 5)``, its phase ``9.2f``, and the same for E_phi. Python's
# ``%`` and ``format`` share one float formatter (``PyOS_double_to_string``),
# so a ``%8.2f`` cell is the ``{:8.2f}`` cell byte for byte, ``-0.00`` and
# ``inf`` included, and ``%-6s`` is ``ljust(6)``; formatting a 1387-row table
# through one template is what makes the RP section cheap on SimNEC's
# every-call pattern. A :class:`PatternRow` IS the argument tuple: its fields
# are in exactly this column order.
_PATTERN_ROW = (
    f"%8.2f%9.2f%11.2f%8.2f%8.2f%11.5f%9.2f  %-{_SENSE_WIDTH}s%15.5E%9.2f%15.5E%9.2f"
)


def _pattern(block: PatternBlock) -> list[str]:
    """One ``RP`` answer.  The 3-D trailer prints only when it is carried."""
    columns = _PATTERN_COLUMNS
    if block.directive:
        columns = (
            columns[0].replace(
                "          - POWER GAINS -        ", "       - DIRECTIVE GAINS -       "
            ),
            *columns[1:],
        )
    if block.range_m is None:
        lines = [_PATTERN_HEADING, "", *columns]
    else:
        lines = [
            _PATTERN_HEADING,
            _PATTERN_RANGE_INDENT + "RANGE=" + _e(block.range_m, 13, 6) + " METERS",
            _PATTERN_RANGE_INDENT
            + "EXP(-JKR)/R="
            + _e(1.0 / block.range_m, 12, 5)
            + " AT PHASE"
            + f"{block.range_phase_deg:7.2f}"
            + " DEGREES",
            "",
        ]
        if block.lower_range_mag is not None:
            lines += [
                " " * 39
                + "LOWER MEDIUM - EXP(-JKR)/R="
                + _e_fortran(block.lower_range_mag, 12, 5)
                + " AT PHASE"
                + f"{block.lower_range_phase_deg:7.2f}"
                + " DEGREES",
            ]
        lines += [
            "",
            *columns[:2],
            _PATTERN_RANGE_UNITS,
        ]
    lines += [_PATTERN_ROW % row for row in block.rows]
    if block.average_power_gain is not None:
        lines += [
            "",
            "",
            "   AVERAGE POWER GAIN="
            + _e_nan(block.average_power_gain, 12, 5)
            + "       SOLID ANGLE USED IN AVERAGING=("
            + f"{block.solid_angle_pi:7.4f}"
            + ")*PI STERADIANS.",
            "",
            "   POWER RADIATED ASSUMING RADIATION INTO 4*PI STERADIANS ="
            + _e_nan(block.power_radiated_4pi, 12, 5)
            + " WATTS",
        ]
    if block.normalized_kind:
        lines += _blank(_NORMALIZED_LEAD) + _normalized(block)
    return lines


def _normalized(block: PatternBlock) -> list[str]:
    """The NORMALIZED GAIN table: heading, the gain's name, the factor,
    the three column groups and the cells, column by column."""
    cells = block.normalized
    base, extra = divmod(len(cells), _NORMALIZED_GROUPS)
    starts, lengths = [], []
    start = 0
    for group in range(_NORMALIZED_GROUPS):
        length = base + (group < extra)
        starts.append(start)
        lengths.append(length)
        start += length
    lines = [
        _NORMALIZED_HEADING,
        "",
        _NORMALIZED_KINDS[block.normalized_kind].rjust(53),
        " " * 38 + f"NORMALIZATION FACTOR ={block.normalization_db:9.2f} DB",
        "",
        *_NORMALIZED_COLUMNS,
    ]
    for line in range(lengths[0]):
        lines.append(
            _NORMALIZED_SEPARATOR.join(
                _NORMALIZED_CELL % cells[starts[group] + line]
                for group in range(_NORMALIZED_GROUPS)
                if line < lengths[group]
            )
        )
    return lines


def _pattern_gap(block: PatternBlock) -> int:
    """The blank run after one ``RP`` answer: five after the pattern, three
    after a NORMALIZED GAIN table (captured: four blank lines then the next
    card's echo, against six without the table)."""
    return _SECTION_GAP if block.normalized_kind else _PATTERN_GAP


def _run_sections(data: RunData, *, requests_only: bool = False) -> list[str]:
    """One run's results, from the network excitation through the patterns:
    everything a run prints after the solve, each section followed by its
    captured gap. A single-run printout prints it once; a multi-run deck
    (momwire#1237) prints it once per ``XQ`` block. ``requests_only``: a
    run that changed no source prints its near fields and patterns alone
    (an ``RP`` after an ``XQ``, probed on x13, momwire 0.79.2)."""
    body: list[str] = []
    if requests_only:
        for near in data.near_fields:
            body += _near_field(near)
            body += _blank(_SECTION_GAP)
        for block in data.patterns:
            body += _pattern(block)
            body += _blank(_pattern_gap(block))
        return body
    if data.network_excitation:
        body += [_NETWORK_EXCITATION_HEADING, "", *_PORT_COLUMNS]
        body += [_port_row(row) for row in data.network_excitation]
        body += _blank(_SECTION_GAP)
    if data.sources:
        body += [_ANTENNA_INPUT_HEADING, "", *_PORT_COLUMNS]
        body += [_port_row(row) for row in data.sources]
        body += _blank(_SECTION_GAP)
    if data.currents and data.print_currents:
        body += _currents(data)
        body += _blank(_SECTION_GAP)
    if data.charges:
        body += _charges(data)
        body += _blank(_SECTION_GAP)
    if data.power is not None:
        body += _power_budget(data.power)
        body += _blank(_SECTION_GAP)
    for near in data.near_fields:
        body += _near_field(near)
        body += _blank(_SECTION_GAP)
    for block in data.patterns:
        body += _pattern(block)
        body += _blank(_pattern_gap(block))
    return body


# The cards that close a structure. EN closes the last (and every EZNEC
# deck); NX closes one structure of a chained stream and opens the next.
# Either is echoed AFTER the results, numbered as the card would have been.
_STRUCTURE_TERMINATORS = frozenset({"EN", "NX"})


def _terminator(cards: list[Card]) -> Card | None:
    """The structure's closing card (``EN``, or ``NX`` in a chained stream)
    when the echo ends with one, else ``None``."""
    if cards and cards[-1].mnemonic in _STRUCTURE_TERMINATORS:
        return cards[-1]
    return None


def _closing(seconds: float, *, closing: bool) -> list[str]:
    """The ``RUN TIME`` trailer, or nothing for a structure an ``NX`` closed.

    The licensed engine prints ``RUN TIME`` once per run of the program, at
    its end: a structure that ``NX`` closes is followed straight away by the
    next structure's ``1`` and header, and the stream's last structure
    carries the one ``RUN TIME`` (measured black-box on a two-structure
    deck)."""
    if not closing:
        return []
    from ... import _times

    if _times.current() is not None:  # MOMWIRE_TIMES: measured, and says so
        return ["", f"{_RUN_TIME_LABEL}{seconds:10.3f} SEC. (WALL CLOCK)"]
    return ["", f"{_RUN_TIME_LABEL}{seconds:10.3f}"]


def render_multi_printout(
    deck: Nec5Deck,
    runs: list[RunData],
    *,
    basis: str | None = None,
    closing: bool = True,
    run_seconds: float | None = None,
) -> str:
    """A multi-run NEC-5 printout (momwire#1237): one ``XQ`` block per run,
    each block's cards replacing the previous block's sources, as the
    licensed engine lays it out (captured off it, a SimNEC four-port deck):

      * the structure and run 1's card echoes, then the frequency,
        environment, loading and timing ONCE — the matrix is the run's and
        every later block reuses it;
      * run 1's results;
      * per later block: one blank, that block's card echoes (numbered on
        through the deck), ``_SECTION_GAP`` blanks, and its results;
      * the ``EN`` echo and one ``RUN TIME``.

    `deck` is the WHOLE deck (its text supplies every card echo); `runs` are
    the per-block answers in block order.
    """
    cards = _post_ge_cards(deck.source_text)
    terminator = _terminator(cards)
    numbered = [(i, c) for i, c in enumerate(cards, start=1) if c is not terminator]
    # The echo groups follow EXECUTION, not the XQ blocks: an RP runs the
    # solution on the spot, so a block written `EX .. RP .. XQ` executes at
    # its RP, and the XQ after it (nothing changed since) runs nothing and is
    # echoed at the head of the next group, or before EN (captured: the
    # two-port fixture, lines 205 and 335). A block with no RP executes at
    # its XQ (the SimNEC Cardioid deck). A run closes at the first RP or XQ
    # after a change.
    blocks: list[list[tuple[int, Card]]] = []
    pending: list[tuple[int, Card]] = []
    changed = True
    for item in numbered:
        pending.append(item)
        mnemonic = item[1].mnemonic
        if mnemonic in ("RP", "XQ"):
            if changed:
                blocks.append(pending)
                pending = []
                changed = False
        else:
            changed = True
    if len(blocks) != len(runs):
        raise ValueError(f"{len(blocks)} executed runs and {len(runs)} answers")
    first = runs[0]
    body: list[str] = []
    body += _times_environment()
    body += _structure_specification(deck, first)
    body += _blank(_STRUCTURE_GAP)
    body += [_card_echo(i, c) for i, c in blocks[0]]
    body += _blank(_STRUCTURE_GAP)
    body += _frequency(first)
    body += _blank(_SECTION_GAP)
    body += _environment(first)
    body += _blank(_SECTION_GAP)
    body += _loading(first)
    body += _blank(_SECTION_GAP)
    body += _timing(first)
    body += _blank(_SECTION_GAP)
    if first.networks:
        body += _network_data(first)
        body += _blank(_SECTION_GAP)
    body += _run_sections(first)
    for block, data in zip(blocks[1:], runs[1:], strict=True):
        body.append("")
        body += [_card_echo(i, c) for i, c in block]
        body += _blank(_SECTION_GAP)
        body += _run_sections(data)
    body.append("")
    body += [_card_echo(i, c) for i, c in pending]
    if terminator is not None:
        body.append(_card_echo(len(cards), terminator))
    seconds = sum(r.run_seconds for r in runs) if run_seconds is None else run_seconds
    body += _closing(seconds, closing=closing)
    return render_header(deck.source_text, basis=basis) + "\n".join(body) + "\n"


@dataclass(frozen=True)
class SequenceRun:
    """One run of a sequence deck (:func:`render_sequence_printout`): the
    cards echoed with it (post-``GE`` indices), its answers (one per
    frequency), and how it prints -- ``full`` (a new ``FR``, or the first
    run: every frequency a whole block) or results only, at the frequency in
    force; ``requests_only`` for a results-only run whose cards change no
    source (only its near fields and patterns print)."""

    cards: tuple[int, ...]
    answers: tuple[RunData, ...]
    full: bool
    requests_only: bool = False


def render_sequence_printout(
    deck: Nec5Deck,
    runs: list[SequenceRun],
    tail: list[int],
    *,
    basis: str | None = None,
    closing: bool = True,
    run_seconds: float | None = None,
) -> str:
    """A deck read as the licensed NEC-5 reads it, a program top to bottom
    (momwire 0.79.2): each ``RP`` / ``XQ`` runs with the ``FR`` in force at
    that point, so an ``FR`` after an ``XQ`` starts a new frequency loop
    (probed black-box on x13, every shape served here):

      * the structure, then the first run's card echoes and, per frequency,
        a whole block -- frequency, environment, loading (``ALLOCATE CM:``
        in the printout's first block only), timing, results -- one blank
        more between blocks (:func:`render_stepped_printout`'s);
      * per later run: one blank, its card echoes, then either whole blocks
        per frequency (it carries an ``FR``; ``_STRUCTURE_GAP`` blanks after
        the echoes, as after the first) or its results only, at the
        frequency in force (``_SECTION_GAP`` blanks, the multi-run layout),
        a run that changes no source printing only its near fields and
        patterns;
      * the echoes after the last run, the terminator's and one ``RUN TIME``.
    """
    cards = _post_ge_cards(deck.source_text)
    terminator = _terminator(cards)
    first = runs[0].answers[0]
    body: list[str] = []
    body += _times_environment()
    body += _structure_specification(deck, first)
    body += _blank(_STRUCTURE_GAP)
    allocate = True
    for r, run in enumerate(runs):
        if r:
            body.append("")
        body += [_card_echo(i + 1, cards[i]) for i in run.cards]
        if run.full:
            body += _blank(_STRUCTURE_GAP)
            for k, data in enumerate(run.answers):
                if k:
                    body.append("")
                body += _frequency(data)
                body += _blank(_SECTION_GAP)
                body += _environment(data)
                body += _blank(_SECTION_GAP)
                body += _loading(data, allocate=allocate)
                allocate = False
                body += _blank(_SECTION_GAP)
                body += _timing(data)
                body += _blank(_SECTION_GAP)
                if data.networks:
                    body += _network_data(data)
                    body += _blank(_SECTION_GAP)
                body += _run_sections(data)
        else:
            body += _blank(_SECTION_GAP)
            for data in run.answers:
                body += _run_sections(data, requests_only=run.requests_only)
    body.append("")
    body += [_card_echo(i + 1, cards[i]) for i in tail]
    if terminator is not None:
        body.append(_card_echo(len(cards), terminator))
    seconds = (
        sum(d.run_seconds for run in runs for d in run.answers)
        if run_seconds is None
        else run_seconds
    )
    body += _closing(seconds, closing=closing)
    return render_header(deck.source_text, basis=basis) + "\n".join(body) + "\n"


def render_stepped_printout(
    deck: Nec5Deck,
    runs: list[RunData],
    *,
    basis: str | None = None,
    closing: bool = True,
    run_seconds: float | None = None,
) -> str:
    """A stepping-``FR`` printout (momwire#1508): the one run answered at each
    frequency in turn, as the licensed NEC-5 lays it out (probed black-box,
    ``tests/fixtures/eznec_fr_step_1508``):

      * the structure, then the card echoes through the card that runs the
        sweep (the first ``RP`` or ``XQ``);
      * per frequency, the frequency, environment, loading and timing
        sections and the run's results — a frequency block is a whole
        single-run body, and ``ALLOCATE CM:`` prints in the first one only;
        one blank more separates a block from the one before it;
      * the echoes left after the sweep (an ``XQ`` after an ``RP``), the
        ``EN`` echo and one ``RUN TIME``.

    `runs` are the answers in frequency order.
    """
    cards = _post_ge_cards(deck.source_text)
    terminator = _terminator(cards)
    numbered = [(i, c) for i, c in enumerate(cards, start=1) if c is not terminator]
    run_at = next(k for k, (_, c) in enumerate(numbered) if c.mnemonic in ("RP", "XQ"))
    first = runs[0]
    body: list[str] = []
    body += _times_environment()
    body += _structure_specification(deck, first)
    body += _blank(_STRUCTURE_GAP)
    body += [_card_echo(i, c) for i, c in numbered[: run_at + 1]]
    body += _blank(_STRUCTURE_GAP)
    for k, data in enumerate(runs):
        if k:
            body.append("")
        body += _frequency(data)
        body += _blank(_SECTION_GAP)
        body += _environment(data)
        body += _blank(_SECTION_GAP)
        body += _loading(data, allocate=k == 0)
        body += _blank(_SECTION_GAP)
        body += _timing(data)
        body += _blank(_SECTION_GAP)
        if data.networks:
            body += _network_data(data)
            body += _blank(_SECTION_GAP)
        body += _run_sections(data)
    body.append("")
    body += [_card_echo(i, c) for i, c in numbered[run_at + 1 :]]
    if terminator is not None:
        body.append(_card_echo(len(cards), terminator))
    seconds = sum(r.run_seconds for r in runs) if run_seconds is None else run_seconds
    body += _closing(seconds, closing=closing)
    return render_header(deck.source_text, basis=basis) + "\n".join(body) + "\n"


def render_printout(
    deck: Nec5Deck,
    data: RunData,
    *,
    basis: str | None = None,
    closing: bool = True,
    run_seconds: float | None = None,
) -> str:
    """A complete NEC-5 printout: U1's header, then everything through ``RUN TIME``.

    ``deck`` supplies what the printout ECHOES (its comment block, its
    geometry cards, its post-``GE`` card images); ``data`` supplies every
    number the run produced.  Nothing is computed here.

    ``basis`` reaches line 2's engine stamp and nothing else — it is the name
    of the formulation that produced ``data``, carried rather than inferred,
    because this module solves nothing and has no way to ask.

    Section order and the blank lines between sections are the captures',
    and the last card echo is the odd one out: ``EN`` is echoed AFTER the
    results, with the line number it would have had at the top, because the
    engine reads it only once the run it terminates is over.

    In an ``NX``-chained stream the same slot holds the ``NX`` echo, and
    ``closing=False`` drops the ``RUN TIME`` trailer from every structure but
    the last, whose ``run_seconds`` is the stream's total (:func:`_closing`).
    Both default to the one-structure printout, byte for byte.
    """
    cards = _post_ge_cards(deck.source_text)
    terminator = _terminator(cards)
    body: list[str] = []
    body += _times_environment()
    body += _structure_specification(deck, data)
    body += _blank(_STRUCTURE_GAP)
    body += [
        _card_echo(index, card)
        for index, card in enumerate(cards, start=1)
        if card is not terminator
    ]
    body += _blank(_STRUCTURE_GAP)
    body += _frequency(data)
    body += _blank(_SECTION_GAP)
    body += _environment(data)
    body += _blank(_SECTION_GAP)
    body += _loading(data)
    body += _blank(_SECTION_GAP)
    body += _timing(data)
    body += _blank(_SECTION_GAP)
    if data.networks:
        body += _network_data(data)
        body += _blank(_SECTION_GAP)
    body += _run_sections(data)
    body.append("")
    if terminator is not None:
        body.append(_card_echo(len(cards), terminator))
    seconds = data.run_seconds if run_seconds is None else run_seconds
    body += _closing(seconds, closing=closing)
    return render_header(deck.source_text, basis=basis) + "\n".join(body) + "\n"
