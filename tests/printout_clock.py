"""A printout's wall-clock readings, masked so two renders of one deck compare
equal whatever the machine's speed or load.

The NEC-4.2 slot and 4nec2's NEC-2 printout measure time, as the licensed
engines do: ``FILL=`` and ``FACTOR=`` (F9.3 seconds) under MATRIX TIMING and
the ``RUN TIME =`` trailer (F10.3). The NEC-2 portal prints ``FILL:`` and
``FACTOR:`` in msec. Nothing else in a printout differs run to run.

The mask takes the WHOLE field: the label's padding AND the reading. A
fixed-width field keeps its width by trading padding for digits, so a mask
that kept the padding still carried the clock's magnitude: ``FILL=    <clock>``
under 10 s and ``FILL=   <clock>`` at or over it. That made the stable-path
tripwire fail on a loaded box (a Sommerfeld deck's fill crossing 10 s) with
nothing moved but time. Every field becomes ``<label> <clock>``, one space,
whatever it read.

Idempotent: an already-masked field (a golden) masks to itself, so a golden
written by an older mask normalises the same way a fresh render does.
"""

from __future__ import annotations

import re
from typing import overload

CLOCK_MASK = "<clock>"

_LABELS = r"FILL=|FACTOR=|RUN TIME =|FILL:|FACTOR:"
_READING = r" *(?:\d+(?:\.\d+)?|<clock>)"
_CLOCK = re.compile(rf"({_LABELS}){_READING}", re.MULTILINE)
_CLOCK_BYTES = re.compile(_CLOCK.pattern.encode("ascii"), re.MULTILINE)


@overload
def mask_clocks(text: str) -> str: ...
@overload
def mask_clocks(text: bytes) -> bytes: ...
def mask_clocks(text: str | bytes) -> str | bytes:
    """``text`` with every wall-clock field, padding included, replaced by
    ``<label> <clock>``."""
    if isinstance(text, bytes):
        return _CLOCK_BYTES.sub(rb"\1 " + CLOCK_MASK.encode("ascii"), text)
    return _CLOCK.sub(rf"\1 {CLOCK_MASK}", text)
