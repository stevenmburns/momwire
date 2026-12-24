"""Line 2 keeps the basis name when a long feature stamp fills 79 columns
(momwire#2324).

The feature stamp gives, not the basis: ``uncertified on this platform``
shortens to ``uncertified``, then ``+name`` tokens after the first become
one ``+...``. Pinned over every registered feature, certified and not,
every short and long basis name, and the whole registry at once, for the
Python writer and the C++ one alike.
"""

from __future__ import annotations

import re

import pytest

from momwire import _accel, _features
from momwire.dropin.nec5 import _printout
from momwire.dropin.nec5._printout import compose_stamp, engine_stamp

V, VAR = "0.103.0", "avx2"
LONG = " uncertified on this platform"
BASES = [
    "bs2", "bs1", "sg", "razor2p", "sinusoidal", "hmatrix", "arrayblock",
    "nec5-bs2", "nec42-bs2", "nec5-razor2p", "nec42-sinusoidal",
]  # fmt: skip
NAMES = list(_features.FEATURES)


def stamp_text(names, certified):
    text = "".join(f"+{n}" for n in names)
    return text if certified else text + LONG


def check(line, basis, names, certified):
    assert len(line) <= 79, line
    fields = line.split()
    assert fields[:4] == ["momwire", V, basis, VAR], line
    tokens = [t for t in re.findall(r"\+\w+", line)]
    for t in tokens:
        assert t[1:] in names, line
    if not certified:
        assert "uncertified" in line, line
    return tokens


@pytest.mark.parametrize("certified", [True, False])
@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize("name", NAMES)
def test_one_feature_keeps_basis_and_name_whole(name, basis, certified):
    line = compose_stamp(basis, V, VAR, stamp_text([name], certified))
    assert check(line, basis, [name], certified) == [f"+{name}"]


@pytest.mark.parametrize("certified", [True, False])
@pytest.mark.parametrize("basis", BASES)
def test_every_feature_at_once_keeps_the_basis(basis, certified):
    line = compose_stamp(basis, V, VAR, stamp_text(NAMES, certified))
    tokens = check(line, basis, NAMES, certified)
    assert tokens[0] == f"+{NAMES[0]}"
    if len(line) < 79 and "+..." not in line:
        assert len(tokens) == len(NAMES)


def test_the_issue_line_keeps_the_basis_and_the_short_marker():
    line = compose_stamp("bs2", V, VAR, "+partial_rotational_symmetry" + LONG)
    assert line == " momwire 0.103.0 bs2 avx2 +partial_rotational_symmetry uncertified"


def test_names_past_the_first_become_one_marker():
    line = compose_stamp("nec42-sinusoidal", V, VAR, stamp_text(NAMES[:5], False))
    assert line == " momwire 0.103.0 nec42-sinusoidal avx2 +pair_reuse+... uncertified"
    assert len(line) <= 79


def test_a_line_that_fits_is_unchanged():
    for basis in BASES:
        for fixed in ("", "+pair_reuse", "+mixed_lu" + LONG):
            uncut = f" momwire {V} {basis} {VAR}" + (f" {fixed}" if fixed else "")
            if len(uncut) <= 79:
                assert compose_stamp(basis, V, VAR, fixed) == uncut


@pytest.mark.parametrize("certified", [True, False])
def test_engine_stamp_end_to_end(monkeypatch, certified):
    # The first three registered, not the last three: the registry's tail
    # moves with every new feature, and when the FIRST name shown is too long
    # to leave room for the longest basis (partial_rotational_symmetry, 27
    # letters, leaves 12 columns to nec42-sinusoidal's 16) `compose_stamp`
    # keeps the stamp whole and cuts the basis by design (its step 6), which
    # is not what this wiring check is about.
    monkeypatch.setattr(
        _features, "stamp", lambda **_: stamp_text(NAMES[:3], certified)
    )
    monkeypatch.setattr(_printout, "_momwire_version", lambda: V)
    monkeypatch.setattr(_printout, "_accelerator_variant", lambda: VAR)
    for basis in BASES:
        check(engine_stamp(basis), basis, NAMES, certified)


@pytest.fixture
def cxx():
    acc = _accel.acc
    if acc is None or not hasattr(acc, "nec5_engine_stamp"):
        pytest.skip("the compiled writer is not loaded")
    return acc.nec5_engine_stamp


@pytest.mark.parametrize("certified", [True, False])
@pytest.mark.parametrize("basis", BASES)
def test_the_c_plus_plus_writer_agrees(cxx, basis, certified):
    groups = [[n] for n in NAMES] + [NAMES, NAMES[:5], NAMES[-3:]]
    for names in groups:
        for prefix in ("", "(stale: 0.66.0)"):
            fixed = " ".join(p for p in (prefix, stamp_text(names, certified)) if p)
            assert cxx(basis, V, VAR, fixed, "", "") == compose_stamp(
                basis, V, VAR, fixed
            ), fixed
