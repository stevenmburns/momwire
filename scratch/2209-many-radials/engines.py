"""The two engines on one deck text (the licensed NEC-5 as a black box, its
printout read for numbers only; momwire's NEC-5 drop-in in-process), and the
plan's probe patches P1-P3 (PLAN.md)."""

from __future__ import annotations

import contextlib
import re
import subprocess
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

NEC5 = Path.home() / "bin" / "nec5-licensed"
_NUM = r"[-+]?\d\.\d+E[-+]\d+"


def z_of(text):
    i = text.index("ANTENNA INPUT PARAMETERS")
    for line in text[i:].splitlines()[1:12]:
        nums = re.findall(_NUM, line)
        if len(nums) >= 8:
            return complex(float(nums[4]), float(nums[5]))
    raise ValueError("no impedance row")


def z_nec5(text):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "in.nec").write_text(text)
        subprocess.run(
            [str(NEC5), "in.nec", "out.nec"], cwd=td, check=True, capture_output=True
        )
        return z_of((p / "out.nec").read_text(errors="replace"))


# --------------------------------------------------------------------------
# probe patches (momwire side only)
# --------------------------------------------------------------------------

COUNT = {"two_radius_blocks": 0}


@contextmanager
def floor(sep):
    """P1: the crossing-node separation floor at `sep` metres."""
    from momwire import _below_interface as bi

    orig = bi.MIN_CROSSING_NODE_SEPARATION_M
    bi.MIN_CROSSING_NODE_SEPARATION_M = float(sep)
    try:
        yield
    finally:
        bi.MIN_CROSSING_NODE_SEPARATION_M = orig


@contextmanager
def several_node_members():
    """P2: with several crossing nodes the ABOVE side takes the node-member
    rule when every node's above member has one radius; the BELOW side keeps
    the whole-side rule; the two-radius x several-nodes refusal is skipped."""
    from momwire import _below_interface as bi
    from momwire import _medium_spec as ms

    orig_cj, orig_am = bi.crossing_junctions, bi.crossing_above_member

    def above_members(crossing, groups, media):
        return [[w for w, _e in groups[j] if media[w] == ms.ABOVE][0] for j in crossing]

    def am(crossing, groups, media):
        if len(crossing) <= 1:
            return orig_am(crossing, groups, media)
        return above_members(crossing, groups, media)[0]

    def cj(media, groups, grounded, polylines, ground_z, radii, *, two_radius=False):
        r = np.asarray(radii, dtype=float)
        crossing = orig_cj(
            media,
            groups,
            grounded,
            polylines,
            ground_z,
            np.full_like(r, r[0]),
            two_radius=two_radius,
        )
        if float(r.max()) - float(r.min()) > 0.0 and crossing:
            if not two_radius:
                raise NotImplementedError("P2: per-wire radii without two_radius")
            if len(crossing) > 1:
                ra = {float(r[w]) for w in above_members(crossing, groups, media)}
                if len(ra) != 1:
                    raise NotImplementedError(
                        f"P2: crossing nodes' above members disagree: {sorted(ra)}"
                    )
            bi.crossing_side_radii(
                media,
                r,
                am(crossing, groups, media),
                bi.crossing_below_member(crossing, groups, media),
            )
        return crossing

    bi.crossing_junctions, bi.crossing_above_member = cj, am
    try:
        yield
    finally:
        bi.crossing_junctions, bi.crossing_above_member = orig_cj, orig_am


@contextmanager
def a_above_is(a_above):
    """P3: name the node's above radius explicitly (the candidate rule)."""
    from momwire import _below_interface as bi

    orig = bi.two_radius_crossing

    def forced(media, radii, crossing, groups):
        two = orig(media, radii, crossing, groups)
        return None if two is None else (float(a_above), two[1])

    bi.two_radius_crossing = forced
    try:
        yield
    finally:
        bi.two_radius_crossing = orig


@contextmanager
def count_two_radius():
    from momwire import _crossing_fill as cf

    orig = cf.cross_complete_blocks_two_radius

    def wrapped(*a, **k):
        COUNT["two_radius_blocks"] += 1
        return orig(*a, **k)

    cf.cross_complete_blocks_two_radius = wrapped
    try:
        yield
    finally:
        cf.cross_complete_blocks_two_radius = orig


def z_momwire(text, basis="bs2", *, sep=None, members=False, a_above=None):
    """Z_in through the drop-in, with the probe patches the call names."""
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5 import _serve

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.ExitStack() as st:
            if sep is not None:
                st.enter_context(floor(sep))
            if members:
                st.enter_context(several_node_members())
            if a_above is not None:
                st.enter_context(a_above_is(a_above))
            st.enter_context(count_two_radius())
            run = _serve.serve(parse_nec5(text), basis=basis)
    return complex(run.sources[0].impedance)
