"""The two engines on one deck text: the licensed NEC-5 (black box, its
printout read for numbers only) and momwire's NEC-5 drop-in in-process."""

from __future__ import annotations

import contextlib
import re
import subprocess
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

from momwire import _below_interface, _crossing_fill
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve

NEC5 = Path.home() / "bin" / "nec5-licensed"
_NUM = r"[-+]?\d\.\d+E[-+]\d+"


def z_of(text):
    i = text.index("ANTENNA INPUT PARAMETERS")
    for line in text[i:].splitlines()[1:12]:
        nums = re.findall(_NUM, line)
        if len(nums) >= 8:
            return complex(float(nums[4]), float(nums[5]))
    raise ValueError("no impedance row")


def nec5_printout(text):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "in.nec").write_text(text)
        subprocess.run(
            [str(NEC5), "in.nec", "out.nec"], cwd=td, check=True, capture_output=True
        )
        return (p / "out.nec").read_text(errors="replace")


def z_nec5(text):
    return z_of(nec5_printout(text))


@contextmanager
def a_below_is(a_below):
    """Name the node's buried radius explicitly (the candidate rule), every
    other reading production's. `two_radius_crossing` is what every crossing
    family's context reads."""
    orig = _below_interface.two_radius_crossing

    def forced(media, radii, crossing, groups):
        two = orig(media, radii, crossing, groups)
        return None if two is None else (two[0], float(a_below))

    _below_interface.two_radius_crossing = forced
    try:
        yield
    finally:
        _below_interface.two_radius_crossing = orig


@contextmanager
def one_scalar_below():
    """The pre-#2192 spelling: EVERY below term at the one scalar `a_below`
    (the far radials' line tests included), so that `a_below` moves the node
    member's line tests too."""
    g, r = _crossing_fill.below_line_groups, _crossing_fill.below_node_radii
    _crossing_fill.below_line_groups = lambda ctx, b_idx: None
    _crossing_fill.below_node_radii = lambda ctx, ax: None
    try:
        yield
    finally:
        _crossing_fill.below_line_groups, _crossing_fill.below_node_radii = g, r


def z_momwire(text, basis="bs2", a_below=None, scalar=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.ExitStack() as st:
            if a_below is not None:
                st.enter_context(a_below_is(a_below))
            if scalar:
                st.enter_context(one_scalar_below())
            run = _serve.serve(parse_nec5(text), basis=basis)
    return complex(run.sources[0].impedance)
