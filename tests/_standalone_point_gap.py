"""Reading the point-gap advisory off a launcher's stderr (momwire#2539), for
the modules that hold an executable's stderr to its launcher's."""

from __future__ import annotations

import re

# Python's own display of a warning: `<file>:<line>: <class>: <text>`, then
# that line of the file, indented by two.
_LOCATED = re.compile(
    rb"^[^\r\n]+?:\d+: (PointGapConvention: [^\n]*\n)(?:  [^\n]*\n)?", re.M
)


def without_location(stderr: bytes) -> bytes:
    """`stderr` with the advisory's source location removed and its text
    kept. Only `momwire-nec2c-*` on bare stdin prints one: the launcher
    script's path and line, which an executable does not have."""
    return _LOCATED.sub(rb"\1", stderr)


def advisories(stderr: bytes) -> list[bytes]:
    """The advisory's lines, however displayed."""
    return re.findall(rb"^PointGapConvention: [^\n]*\n", without_location(stderr), re.M)
