"""momwire#2494: razor2p's `bend_exact_kernel` on the executables' C++ route.

The correction (`_bend_exact_kernel`: the pair plan, the exact moments less
the fill's own, the fill algebra) is carried into the Python-free front fill
(`_razor_bend_core.h`), which the nec5-razor2p executable and the C++ seam
share. The feature's reach is 9 (2026-12-26), and it is on by default since
2026-12-27, so a release build runs it with MOMWIRE_X_BEND_EXACT_KERNEL
unset (EXE_FEATURES), withdraws it at "0", and names it on line 2 in neither
case, as the launcher does. Until 2026-12-26 a certification build
(CMake MW_EXE_CERTIFY=bend_exact_kernel) held its bytes to the launcher's;
that branch went with the promotion.

Held here, on the invented decks of tests/data/bend_exact_kernel_2494, the
stable-path bends of tests/fixtures/stable_path_bends_2494, and the two of
tests/data/razor_bend_exact_kernel_exe_2494 (an inverted L over a perfect
ground, two frequencies; a buried radial bent once; a vertical meeting a
buried bent L at a knot in the plane, whose pair across the knot keeps the
fill's kernel; an inverted L over a detached bent radial, bends in both
media), and the buried bends of
tests/data/razor_bend_exact_kernel_buried_2494 (loops, a V, in soil), which
the correction serves in each medium's own fill on both routes (the #2498
follow-up). bs2's executable decks are its own test's, not these:

- in process, the C++ seam with the feature asked for
  (`nec5_razor_seam(features=)`) is the Python seam with it on: every
  keyword, the mesh, and X and Y bit for bit on Linux (`seam_compare`, the
  executable route's own gate). Its pair count is Python's plan size, fill
  for fill, and wherever the plan has a pair X moves against the C++ off
  answer, so the gate cannot pass with the correction absent; off
  (`features=["-bend_exact_kernel"]`, the variable at "0"), the C++ seam is
  the Python seam off; with nothing asked, both are on;
- with an executable named (MOMWIRE_RAZOR2P_STANDALONE_EXE, razor2p): it
  answers every deck as the launcher does with the variable unset (on by
  default), byte for byte on Linux under the time mask (the feed_break
  gate's rule, 5ffb1d3a: bytes on Linux, PRINTOUT_RTOL_WIN32 / _MACOS
  elsewhere), line 2 the launcher's, naming neither the feature nor an
  "uncertified" note, with MW_EXE_TIMES's pair count equal to Python's, and
  the answer moving against the variable at "0" wherever the plan has a
  pair; and at "0", it answers as the launcher does at "0", with no
  correction counted.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _bend_exact_kernel as B
from momwire import _features
from momwire._accel import acc

pytestmark = [pytest.mark.reach(9), pytest.mark.filterwarnings("ignore")]

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "scripts" / "core_split"
ENV = "MOMWIRE_X_BEND_EXACT_KERNEL"
OWN = ROOT / "tests" / "data" / "razor_bend_exact_kernel_exe_2494"
DECKS = (
    sorted((ROOT / "tests" / "data" / "bend_exact_kernel_2494").glob("*.nec"))
    + sorted((ROOT / "tests" / "fixtures" / "stable_path_bends_2494").glob("*.nec"))
    + sorted(OWN.glob("*.nec"))
)
BURIED = OWN / "buried_bent_radial.nec"
# The buried bends the correction serves medium by medium (the #2498
# follow-up): the executable answers them as the launcher does; the in-process
# seam hook has no below table and stops before their fill.
OWN_BURIED = [BURIED, OWN / "crossing_bent_l.nec", OWN / "detached_bent.nec"]
BURIED_DECKS = OWN_BURIED + sorted(
    (ROOT / "tests" / "data" / "razor_bend_exact_kernel_buried_2494").glob("*.nec")
)
DECKS = DECKS + BURIED_DECKS[len(OWN_BURIED) :]

_needs_hook = pytest.mark.skipif(
    acc is None
    or not hasattr(acc, "nec5_razor_seam")
    or not hasattr(acc, "razor_bend_counts"),
    reason="no accelerator with the C++ seam and its bend counters loaded",
)


def _split(name):
    spec = importlib.util.spec_from_file_location(
        f"core_split_{name}", SPLIT / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def seam():
    sys.path.insert(0, str(SPLIT))
    try:
        fc = _split("front_compare")
    finally:
        sys.path.remove(str(SPLIT))
    return fc, _split("seam_compare")


def _x(text, features=()):
    out = acc.nec5_razor_seam(
        text.encode("latin-1"), solve=True, features=list(features)
    )
    return [np.asarray(p["X"]) for p in out["prepared"] if "X" in p]


def _python_pairs(text, sc):
    """The Python seam's corrections and pairs as the process asks: the plan
    size, summed over the fills that took it (`_bend_exact_kernel.STATS`)."""
    B.clear()
    B.clear_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.python_seam(text)
    return B.STATS["corrections"], B.STATS["pairs"]


# ---- in process: the C++ seam against the Python seam ------------------------


@_needs_hook
@pytest.mark.parametrize("deck", DECKS, ids=lambda p: p.stem)
def test_the_cxx_seam_is_pythons_with_it_on(deck, seam, monkeypatch):
    fc, sc = seam
    text = deck.read_text(encoding="latin-1")
    monkeypatch.setenv(ENV, "1")
    c0, p0, _ = acc.razor_bend_counts()
    B.clear()
    B.clear_stats()
    row, bad = sc.compare(text, acc, fc, features=["bend_exact_kernel"])
    py_corr, py_pairs = B.STATS["corrections"], B.STATS["pairs"]
    c1, p1, _ = acc.razor_bend_counts()
    if deck in BURIED_DECKS:
        # the seam hook has no below table: it stops before the buried fill,
        # which the Python seam corrects (the executable's gate is below)
        assert row["route"] == "declined", row
        assert c1 - c0 == 0 and py_corr >= 1 and py_pairs > 0
        return
    assert row["route"] == "served" and row.get("solves", 0) >= 1, row
    assert bad == [], bad
    assert (c1 - c0, p1 - p0) == (py_corr, py_pairs)
    off = _x(text, ["-bend_exact_kernel"])
    on = _x(text, ["bend_exact_kernel"])
    moved = any(a.tobytes() != b.tobytes() for a, b in zip(on, off))
    assert moved == (py_pairs > 0), (moved, py_pairs)
    # nothing asked: on by default (2026-12-27), the "1" answer bit for bit
    default = _x(text)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(on, default))


_OFF_DECKS = [
    d
    for d in DECKS
    if d.stem in ("ga_324", "arc_600", "invvee_ground", "inverted_l_gn1")
]


@_needs_hook
@pytest.mark.parametrize("deck", _OFF_DECKS, ids=lambda p: p.stem)
def test_the_cxx_seam_off_is_pythons_off(deck, seam, monkeypatch):
    """Withdrawn (the variable at "0", the hook's "-bend_exact_kernel"), the
    C++ seam forms nothing: the Python seam's off answer bit for bit, and no
    correction counted."""
    fc, sc = seam
    monkeypatch.setenv(ENV, "0")
    c0 = acc.razor_bend_counts()
    row, bad = sc.compare(
        deck.read_text(encoding="latin-1"), acc, fc, features=["-bend_exact_kernel"]
    )
    assert row["route"] == "served" and bad == [], (row, bad)
    assert acc.razor_bend_counts() == c0


@_needs_hook
@pytest.mark.parametrize("deck", _OFF_DECKS, ids=lambda p: p.stem)
def test_the_cxx_seam_unasked_is_pythons_default(deck, seam, monkeypatch):
    """Nothing asked of either (on by default since 2026-12-27): the C++
    seam is the Python seam bit for bit, counting Python's corrections."""
    fc, sc = seam
    monkeypatch.delenv(ENV, raising=False)
    c0, p0, _ = acc.razor_bend_counts()
    B.clear()
    B.clear_stats()
    row, bad = sc.compare(deck.read_text(encoding="latin-1"), acc, fc)
    py_corr, py_pairs = B.STATS["corrections"], B.STATS["pairs"]
    c1, p1, _ = acc.razor_bend_counts()
    assert row["route"] == "served" and bad == [], (row, bad)
    assert (c1 - c0, p1 - p0) == (py_corr, py_pairs)


# ---- the executable -----------------------------------------------------------

EXE = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
BASIS = os.environ.get("MOMWIRE_STANDALONE_BASIS", "razor2p")
_needs_exe = pytest.mark.skipif(
    not EXE or BASIS != "razor2p",
    reason="MOMWIRE_RAZOR2P_STANDALONE_EXE does not name a razor2p executable",
)
FILL = re.compile(rb"^( {24}FILL=)[ 0-9.]{9}( SEC\.,  FACTOR=)[ 0-9.]{9}( SEC\.)$")
RUN_TIME = re.compile(rb"^( RUN TIME =)[ 0-9.]{10}$")
PAIRS = re.compile(
    rb"^cxx: bend_exact_kernel corrections (\d+), pairs (\d+), evaluated (\d+)\r?$",
    re.M,
)


def _mask(printout: bytes) -> bytes:
    out = []
    for line in re.split(rb"(\r\n|\n)", printout):
        m = FILL.match(line)
        if m:
            line = m.group(1) + b"<t>" + m.group(2) + b"<t>" + m.group(3)
        else:
            m = RUN_TIME.match(line)
            if m:
                line = m.group(1) + b"<t>"
        out.append(line)
    return b"".join(out)


def _printout_rtol() -> float | None:
    """The fixture gates' platform bar (exe_compare.py's PRINTOUT_RTOL_WIN32 /
    _MACOS, read from its source), or None where the rule is bytes."""
    name = {"win32": "PRINTOUT_RTOL_WIN32", "darwin": "PRINTOUT_RTOL_MACOS"}.get(
        sys.platform
    )
    if name is None:
        return None
    for node in ast.parse((SPLIT / "exe_compare.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return float(ast.literal_eval(node.value))
    raise AssertionError(f"exe_compare.py no longer defines {name}")


def _same_by_platform(got: bytes, want: bytes):
    got, want = _mask(got), _mask(want)
    rtol = _printout_rtol()
    if rtol is None or got == want:
        assert got == want
        return
    q = _split("printout_tolerance").ratio(want, got)
    assert q is not None and q <= rtol, (q, rtol)


# A private resident server per module (one started by another environment
# would answer with that environment's features).
_RUNTIME = tempfile.mkdtemp(prefix="mw-bend-exe-")


def _env(state: str | None, **extra) -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(_features.ENV_PREFIX)
        and k not in {a for f in _features.FEATURES.values() for a in f.aliases}
    }
    env.update(
        MOMWIRE_THREADS="1",
        MOMWIRE_PORTAL_RUNTIME_DIR=_RUNTIME,
        MOMWIRE_BELOW_ANCHORS="off",
    )
    if state is not None:
        env[ENV] = state
    env.update(extra)
    return env


def _run(prog, deck, out, state, **extra):
    return subprocess.run(
        [prog, str(deck), str(out)],
        env=_env(state, **extra),
        capture_output=True,
        check=False,
    )


def _launcher():
    name = "momwire-nec5-razor2p"
    found = shutil.which(name) or str(Path(sys.executable).parent / name)
    assert Path(found).exists(), found
    return found


@_needs_exe
def test_a_release_executable_runs_the_variable(tmp_path):
    """Reach 9, on by default (2026-12-27): the variable unset, on or off,
    the executable answers (exit 0, a printout), line 2 naming neither the
    feature nor an "uncertified" note."""
    for state in (None, "1", "0"):
        out = tmp_path / f"probe{state}.out"
        r = _run(EXE, DECKS[0], out, state)
        assert (r.returncode, r.stdout) == (0, b""), (state, r)
        line2 = out.read_bytes().split(b"\n")[1].rstrip(b"\r")
        assert b"bend_exact_kernel" not in line2, (state, line2)
        assert b"uncertified" not in line2, (state, line2)


@_needs_exe
@pytest.mark.parametrize("deck", DECKS, ids=lambda p: p.stem)
def test_the_executable_answers_as_its_launcher(deck, tmp_path, seam):
    # the variable unset: on by default (2026-12-27)
    got, want = tmp_path / "exe.out", tmp_path / "launcher.out"
    r = _run(EXE, deck, got, None, MW_EXE_TIMES="1")
    assert (r.returncode, r.stdout) == (0, b""), r
    q = _run(_launcher(), deck, want, None)
    assert (q.returncode, q.stdout) == (0, b""), q
    a, b = got.read_bytes(), want.read_bytes()
    assert b"not served by this build" not in a
    la, lb = a.split(b"\n", 2), b.split(b"\n", 2)
    assert b"bend_exact_kernel" not in lb[1], lb[1]
    assert la[1].rstrip(b"\r") == lb[1].rstrip(b"\r"), (la[1], lb[1])
    assert b"uncertified" not in la[1], la[1]
    _same_by_platform(a, b)
    m = PAIRS.search(r.stderr)
    assert m, r.stderr
    corr, pairs = int(m.group(1)), int(m.group(2))
    # the route ran wherever it has pairs: off, the executable prints
    # another answer (line 2 aside); on a deck with none, the same one
    off = tmp_path / "off.out"
    r0 = _run(EXE, deck, off, "0")
    assert (r0.returncode, r0.stdout) == (0, b""), r0
    body_on = _mask(a).split(b"\n")[2:]
    body_off = _mask(off.read_bytes()).split(b"\n")[2:]
    assert (body_on != body_off) == (pairs > 0), (pairs, deck.name)
    if acc is not None:
        _fc, sc = seam
        with pytest.MonkeyPatch.context() as mp:
            mp.delenv(ENV, raising=False)
            assert (corr, pairs) == _python_pairs(
                deck.read_text(encoding="latin-1"), sc
            )


@_needs_exe
@pytest.mark.parametrize("deck", _OFF_DECKS + [BURIED], ids=lambda p: p.stem)
def test_the_executable_off_is_the_launcher_off(deck, tmp_path):
    """The variable at "0" (the default withdrawn): the launcher's bytes at
    "0" under the time mask, line 2 naming nothing, and no correction
    counted."""
    got, want = tmp_path / "exe.out", tmp_path / "launcher.out"
    r = _run(EXE, deck, got, "0", MW_EXE_TIMES="1")
    assert (r.returncode, r.stdout) == (0, b""), r
    q = _run(_launcher(), deck, want, "0")
    assert (q.returncode, q.stdout) == (0, b""), q
    a = got.read_bytes()
    assert b"bend_exact_kernel" not in a.split(b"\n", 2)[1]
    _same_by_platform(a, want.read_bytes())
    m = PAIRS.search(r.stderr)
    assert m and (m.group(1), m.group(2)) == (b"0", b"0"), r.stderr
