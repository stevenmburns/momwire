"""Reading the point-gap advisory off a launcher's stderr (momwire#2539), for
the modules that hold an executable's stderr to its launcher's."""

from __future__ import annotations

import re


def advisories(stderr: bytes) -> list[bytes]:
    """The advisory's lines, as every momwire engine writes them."""
    return re.findall(rb"^PointGapConvention: [^\n]*\n", stderr, re.M)
