"""Whether a tried feature served the deck: the printout's served notes
(momwire#2186).

Line 2 of a drop-in printout names `pair_reuse` and `rotational_symmetry`
when the switch reached a solver that takes them: TRIED, never served
(Steve, 11-28; momwire#2185). EZNEC shows the printout and not stderr, so
whether each one served goes in the printout too, one note per feature line
2 names::

     momwire 0.100.1 bs2 avx2 +pair_reuse+rotational_symmetry
     momwire: pair_reuse not used - too few segments to repay the plan (N < 200)
     momwire: rotational_symmetry used (32 sectors)

WHERE. Each header has blank lines between line 2 and the banner box (three
in the NEC-5 printout, two in the NEC-4.2 and NEC-2D ones). A note REPLACES
one of them, from line 3 on (:func:`place`), so the line count and every
byte from the banner on are what they were: a reader that counts lines or
scans for the banner reads the same file. :data:`NOTED` is two names and
the fewest blanks any writer has is two, so every note fits;
`tests/test_served_notes_2186.py` holds that. A note that ever did not fit
would be dropped, never given a line of its own.

WHAT "USED" MEANS. Measured where the solve decides, never read off the
switch: at the end of each fill (`_fill_report.fill_ended`), the fill
report's own record of what that fill served (`reuse.state`,
`sector.n_sectors` / `sector.declined`). One SOLVE is one solver's fills:
one per frequency (and per structure, and per set of driven sites) in the
drop-ins, and a solver counts as used when any of its fills served (a
restricted refill that reads no plan does not undo the fill that did). Each
header reports the solves made since the previous header in the same deck,
so an ``NX`` chain's structures each say their own:

* every solve used: ``used``, ``used at all <n> solves`` for more than one;
* none: ``not used - <the first solve's reason>`` (``not used at any of <n>
  solves - ...``);
* some: ``used at <k> of <n> solves; not used at the rest - <reason>``.

`rotational_symmetry` adds ``(<n> sectors)`` from its first served solve.
`partial_rotational_symmetry` (momwire#2238) notes the same sector route
under its own name, with the reading served: ``(<n> sectors)``, ``(<G>
group)`` or ``(split, <n> sectors)``. A solver under it tried both, so when
line 2 names both only the partial note is written: one note for the one
route, and the notes never outnumber :data:`NOTED`.
A feature line 2 names but no solve recorded (a deck refused before its
fill) gets no note: there is nothing measured to say.

The reasons are the solvers' own (`pair_reuse_declined`,
`rotational_symmetry_declined`), razor2p's tokens in the advisory's words
(`_fill_report._RAZOR_REASONS`), on one line, latin-1, and the whole note
cut to :data:`WIDTH` columns. The no-Python executables print the same
notes for `pair_reuse`, their one carried feature of the two, from the same
reasons (`_served_note.h`); the exe-vs-launcher gates hold the bytes equal.

Nothing is recorded outside a drop-in's :func:`scope`, so a library solve
pays one context-variable read per fill.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
from typing import NamedTuple

#: The features whose served notes a printout carries, in no order of their
#: own (the notes follow line 2's).
NOTED = ("pair_reuse", "rotational_symmetry")

#: The sector route's other line-2 name (momwire#2238): its note reads the
#: route's `rotational_symmetry` record.
PARTIAL = "partial_rotational_symmetry"

#: A note's columns, at most: the printout's other text lines run to 103 and
#: a Fortran line printer's to 132.
WIDTH = 132

PREFIX = " momwire: "

#: The reason given when a solve declined and named none.
NO_REASON = "no reason given"

#: `pair_reuse`'s detail when bs2's buried fill keyed its cross family
#: (momwire#2237 step 6; `bspline.BURIED_CROSS_KEYED`, and the executables'
#: `_served_note.h`): ``pair_reuse used (buried cross family keyed)``.
CROSS_KEYED = "buried cross family keyed"

# How `_rotational_symmetry`'s decline sentences open.
_ROTATIONAL_PREFIX = "rotational symmetry: "

_SCOPE: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "momwire_served", default=None
)
_TOKENS = itertools.count(1)


class Outcome(NamedTuple):
    """One solve's outcome for one feature."""

    used: bool
    reason: str | None = None  # why not, when not used
    detail: str | None = None  # what it served, when used


@contextlib.contextmanager
def scope():
    """Record the solves made inside, for the headers rendered inside."""
    token = _SCOPE.set({})
    try:
        yield
    finally:
        _SCOPE.reset(token)


def scoped(entry):
    """`entry` run inside its own :func:`scope`."""
    import functools

    @functools.wraps(entry)
    def wrapped(*args, **kwargs):
        with scope():
            return entry(*args, **kwargs)

    return wrapped


def _reason(text: object) -> str:
    """One line of text: a razor2p token in the advisory's words."""
    from ._fill_report import _RAZOR_REASONS

    text = str(text or "")
    text = _RAZOR_REASONS.get(text, text)
    return " ".join(text.split()) or NO_REASON


def _merge(entry: dict, name: str, outcome: Outcome) -> None:
    held = entry.get(name)
    if held is None:
        entry[name] = outcome
    elif not held.used and outcome.used:
        entry[name] = outcome


def record_fill(solver, ledger) -> None:
    """At the end of one fill: what it served of each :data:`NOTED`
    feature, under the solver it belongs to. A feature the fill did not try
    (`reuse` None, no `sector` block) records nothing."""
    held = _SCOPE.get()
    if held is None:
        return
    token = solver.__dict__.get("_served_token")
    if token is None:
        token = solver.__dict__["_served_token"] = next(_TOKENS)
    entry = held.setdefault(token, {})
    reuse = ledger.reuse
    if reuse is not None:
        used = reuse["state"] != "declined"
        # bs2's buried fill serves its cross family keyed (momwire#2237 step
        # 6), its only family: the note says which reuse that was.
        detail = CROSS_KEYED if used and "cross" in reuse["families"] else None
        _merge(
            entry,
            "pair_reuse",
            Outcome(used, None if used else _reason(reuse["declined"]), detail),
        )
    sector_of = getattr(solver, "_fill_report_sector", None)
    sector = None if sector_of is None else sector_of(ledger)
    if sector is not None:
        if sector["declined"] is None:
            if sector.get("group"):
                detail = f"{sector['group']} group"
            elif sector.get("split"):
                detail = f"split, {sector['n_sectors']} sectors"
            else:
                detail = f"{sector['n_sectors']} sectors"
            # A deck read at the looser bar is solved as its symmetric
            # idealisation (`_rotational_symmetry._idealised`); the note says
            # by how much the deck was moved, since EZNEC shows no advisory.
            smap = getattr(solver, "_rotational_map", None)
            mismatch = getattr(smap, "mismatch", None)
            if getattr(smap, "symmetric", None) is not None and mismatch:
                detail += f", deck snapped by up to {mismatch[0]:.2g} m"
            outcome = Outcome(True, detail=detail)
        else:
            reason = _reason(sector["declined"])
            if reason.startswith(_ROTATIONAL_PREFIX):
                # the note names the feature already
                reason = reason[len(_ROTATIONAL_PREFIX) :]
            outcome = Outcome(False, reason)
        _merge(entry, "rotational_symmetry", outcome)


def record_feature(solver, name: str, used: bool) -> None:
    """One solver's outcome for feature `name` where the SOLVER decides it,
    at construction rather than at a fill: `feed_break`, whose break acts or
    not by the deck's ports and mesh alone (momwire#2407). Read by line 2
    (:func:`acted`), not by a note: `name` is not in :data:`NOTED`."""
    held = _SCOPE.get()
    if held is None:
        return
    token = solver.__dict__.get("_served_token")
    if token is None:
        token = solver.__dict__["_served_token"] = next(_TOKENS)
    _merge(held.setdefault(token, {}), name, Outcome(bool(used)))


def acted(name: str) -> bool | None:
    """Whether some solve recorded since the last :func:`take` used feature
    `name`, without consuming the record; None outside a :func:`scope`,
    where nothing is recorded and so nothing is known. Line 2 reads it for
    the features it names only where they acted
    (`_features.Feature.stamp_acted`)."""
    held = _SCOPE.get()
    if held is None:
        return None
    return any(entry[name].used for entry in held.values() if name in entry)


def take() -> dict[str, list[Outcome]]:
    """The solves recorded since the last take, per feature in the order
    their solvers first filled; the record starts again empty."""
    held = _SCOPE.get()
    if not held:
        return {}
    out: dict[str, list[Outcome]] = {}
    for entry in held.values():
        for name, outcome in entry.items():
            out.setdefault(name, []).append(outcome)
    held.clear()
    return out


def note(name: str, solves: list[Outcome], spell=None) -> str | None:
    """Feature `name`'s note from its solves, or None for none. `spell`
    (the printout writer's transliteration) spells a non-latin-1 character
    before the cut, so the cut is the written width."""
    if not solves:
        return None
    n = len(solves)
    used = [s for s in solves if s.used]
    k = len(used)
    reason = next((s.reason for s in solves if not s.used and s.reason), NO_REASON)
    detail = next((s.detail for s in used if s.detail), None)
    tail = f" ({detail})" if detail else ""
    if k == n:
        text = f"{name} used" + ("" if n == 1 else f" at all {n} solves") + tail
    elif k == 0:
        text = (
            f"{name} not used"
            + ("" if n == 1 else f" at any of {n} solves")
            + f" - {reason}"
        )
    else:
        text = (
            f"{name} used at {k} of {n} solves{tail}; not used at the rest - {reason}"
        )
    line = PREFIX + text
    if spell is not None and not line.isascii():
        line = spell(line)
    if len(line) > WIDTH:
        line = line[: WIDTH - 3] + "..."
    return line


def notes(names: list[str], spell=None) -> list[str]:
    """The notes for line 2's feature `names` from the solves recorded since
    the last take (:func:`take`), in line 2's order."""
    solves = take()
    out = []
    for name in names:
        key = name
        if name == PARTIAL:
            key = "rotational_symmetry"
        elif name == "rotational_symmetry" and PARTIAL in names:
            continue
        if key in NOTED:
            text = note(name, solves.get(key, []), spell)
            if text is not None:
                out.append(text)
    return out


def place(lines: list[str], at: int, texts: list[str]) -> list[str]:
    """`texts` written over the blank lines of `lines` from index `at` on,
    in place; a note with no blank line left for it is dropped, so the
    line count never moves."""
    for i, text in enumerate(texts):
        j = at + i
        if j >= len(lines) or lines[j] != "":
            break
        lines[j] = text
    return lines
