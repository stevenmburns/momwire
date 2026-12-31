"""The launchers' advisories on stderr: one routing for every call form
(momwire#2119).

Out of the launcher shell (:mod:`momwire.dropin.nec5._shell`, which uses it
under the same names) so that the NEC-2 portal's bare stdin can route its own
without importing that shell: SimNEC spawns that form by the dozen and does
not read its stderr, so an unrouted advisory a deck fills the pipe and hangs
the session (momwire#2551).
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
import warnings
from collections.abc import Callable
from dataclasses import replace

import momwire_serve_client as _mech

from .. import _features
from ..serve import Seam

# What the launchers print on stderr: the advisories the user's deck raises
# (Python warnings), in the mode MOMWIRE_ADVISORIES names
# (`momwire_serve_client.advisories_mode`, momwire#2119), and by default
# nothing. A launcher's entry point (`_advisories_routed`: the
# shell's `main`, and the NEC-2 portal's bare stdin, momwire#2551) answers with
# `sys.stderr` -- where Python's warning
# display writes -- wrapped in that mode's per-process memory and cap
# (`momwire_serve_client.CappedStderr`, which says why 3072 bytes), or, off,
# pointed at a sink. Either way the printout is unchanged, a
# `warnings.catch_warnings(record=True)` around `main` still records every
# advisory, and the shell's own deliberate lines (the streaming refusal,
# MOMWIRE_TIMES) reach the real stderr, uncapped, through `_stderr()`.
_REAL_STDERR: list = []


def _stderr():
    """The process's real stderr, under `main`'s cap or sink or not."""
    return _REAL_STDERR[-1] if _REAL_STDERR else sys.stderr


def _begin_deck(label: str) -> None:
    """A deck starts on this process's advisories stream: its first advisory
    is written under the divider naming ``label`` (a no-op when off)."""
    if isinstance(sys.stderr, _mech.CappedStderr):
        sys.stderr.begin_deck(label)


def _active_mode() -> str:
    """The mode `main` is writing advisories in; ``deck`` outside it (or
    off), which is how a recorder around a deck has always seen them."""
    if isinstance(sys.stderr, _mech.CappedStderr):
        return sys.stderr.mode
    return "deck"


# The actions that show a warning once per location (or per process); `all`
# mode shows every occurrence instead. `ignore` and `error` are kept, whoever
# installed them.
_ONCE_ACTIONS = frozenset({"default", "module", "once"})


def advisory_text(message: object, category: type[Warning]) -> str:
    """One advisory as the launchers print it (momwire#2186): the category and
    the message, one line, with no path and no source line."""
    return f"{category.__name__}: {message}\n"


def _advisory_format(
    message: object,
    category: type[Warning],
    filename: str,
    lineno: int,
    line: str | None = None,
) -> str:
    return advisory_text(message, category)


@contextlib.contextmanager
def _deck_advisories(mode: str | None = None, *, record: bool = False):
    """A context for one deck's answer in which each of ITS advisories
    displays again, whatever an earlier deck in this process displayed; with
    ``record``, yields the list they are recorded in.

    Python shows a ``default``-action warning once per (text, category,
    line) per process, so in a stream, a warm server or a second ``main`` in
    one interpreter the second deck's identical advisory would vanish.
    Entering :class:`warnings.catch_warnings` invalidates that memory (the
    filters are copied, the registries' version moves), and leaves the
    filters and the display -- a caller's recorder included -- as they were.

    ``mode`` ``all`` (default: :func:`_active_mode`) also shows a deck's
    repeats: within the copy, each once-showing filter becomes ``always``,
    and ``always`` catches what no filter matches, so an ``ignore`` or
    ``error`` filter still wins where it did. ``warnings.defaultaction`` is
    never touched (``catch_warnings`` would not restore it).
    """
    if mode is None:
        mode = _active_mode()
    # The display's format is the module's, which `catch_warnings` leaves
    # alone: restored by hand. A recorder never formats.
    format_before = warnings.formatwarning
    warnings.formatwarning = _advisory_format
    try:
        with warnings.catch_warnings(record=record) as caught:
            if mode == "all":
                warnings.filters[:] = [
                    ("always", *entry[1:]) if entry[0] in _ONCE_ACTIONS else entry
                    for entry in warnings.filters
                ]
                # Appended, and through the API: the registries' version moves.
                warnings.simplefilter("always", append=True)
            yield caught
    finally:
        warnings.formatwarning = format_before


def _advisories_routed(entry: Callable[..., int]) -> Callable[..., int]:
    """Run a launcher entry point with its advisories on stderr in the
    ``MOMWIRE_ADVISORIES`` mode within the per-process cap, or on a sink when
    off (the default).

    A retired feature's variable set to its deleted path is not an advisory
    but the shell's own line, as the executables print it: its note
    (`_features.take_retired_env_notes`, once a process) goes to the real
    stderr in every mode, before the entry runs (momwire#1878)."""

    @functools.wraps(entry)
    def routed(*args: object, **kwargs: object) -> int:
        real = sys.stderr
        _REAL_STDERR.append(real)
        try:
            for note in _features.take_retired_env_notes():
                print(note, file=real, flush=True)
            mode = _mech.advisories_mode()
            if mode != "off":
                # A budget per call: each launcher process makes exactly one.
                sys.stderr = _mech.CappedStderr(real, mode=mode)
                with _deck_advisories(mode):
                    return entry(*args, **kwargs)
            with open(os.devnull, "w", encoding="utf-8") as sink:
                sys.stderr = sink
                return entry(*args, **kwargs)
        finally:
            sys.stderr = _REAL_STDERR.pop()

    return routed


def deck_scoped(the_seam: Seam) -> Seam:
    """``the_seam`` with each answer one deck of this process's advisories:
    its structure's divider (:func:`momwire_serve_client.stream_label`,
    counted from 1 per seam) and its own once-per-location memory. For a
    front end whose stream is a session over a seam (NEC-2's)."""
    count = [0]

    def answer(body: str, terminator: str):
        count[0] += 1
        _begin_deck(_mech.stream_label(count[0]))
        with _deck_advisories():
            return the_seam.answer(body, terminator)

    return replace(the_seam, answer=answer)
