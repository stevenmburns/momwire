"""momwire#2494 / #2497's `bend_exact_kernel` on the bs2 executables' C++ route.

bs2's C++ solve (`bspline_solve_front`, `_nec5_bspline_printout_core.cpp`),
which the nec5-bs2 and nec42-bs2 executables run on both dialects, adds the
bend correction as `BSplineSolver._bend_exact_kernel_fill` does: on exactly
the fills the coaxial exact-kernel correction acts on, after it, on the
free-space block, over the plan of `_bend_exact_kernel_bs2` (its C++ port and
the binding's geometry passes and assembly, one text in `_bend_bs2_core.cpp`).
On a buried deck, and where the kernel is off, it adds nothing, as Python
steps aside there.

The decks: the feature's bs2 ladders (tests/data/bs2_bend_exact_kernel_2497:
the GA loops B and Bh, the 90-degree V D, the 12-gon P fed at a corner and
at a side's middle), the stable-path bends (tests/fixtures/
stable_path_bends_2494) and four invented here (tests/data/
bend_exact_kernel_exe_2494): an inverted V over a perfect and over a
Sommerfeld ground, a vertical over bent buried radials (Python steps aside),
and a fat L fed on segment 1 at its free end.

What is held:

- in every lane, through the in-process hook the executables' route is built
  from (`bspline_nec4_printout(features=["bend_exact_kernel"])`), the NEC-4.2
  slot's printout byte for byte against `_nec4.render(text, basis="bs2")`
  under MOMWIRE_X_BEND_EXACT_KERNEL=1 (the default since 2026-12-27: the
  hook with no `features=` and the variable unset print the same bytes),
  the time lines masked, and every
  solve's Z within ZTOL of Python's in max norm relative to max|Z|. Not to
  the bit: the Python plan's float power (`u ** p`, numpy's SIMD routine on
  an AVX-512 CPU) differs from a product in the last bit, so Z's bits are
  the CPU's, not the route's. Measured on Rocketlake (AVX-512): at most
  4.3e-16 of max|Z|, 3e-14 of the correction's own size. Off (the hook's
  `features=["-bend_exact_kernel"]`, the variable at "0"), the hook prints
  the slot's off bytes. The adversarial half: the hook's on-minus-off
  Z is Python's on-minus-off Z to ZTOL, and on the decks the correction acts
  on (ACTS) it is over 1e-4 of max|Z| -- a route that never ran would be
  the off Z and fail;
- an FR sweep builds the plan once: each frequency is its own run with its
  own front, so the plan comes from a process-wide store keyed on the
  geometry and basis (`bend_bs2::plan_for`, as Python's `plan_for`); a
  7-step sweep reads 1 built, 6 found, in process (`bend_bs2_plan_counts`)
  and on the executable (its MW_EXE_TIMES line);
- the executables themselves, when MOMWIRE_NEC42_STANDALONE_EXE (nec42-bs2)
  or MOMWIRE_RAZOR2P_STANDALONE_EXE with MOMWIRE_STANDALONE_BASIS=bs2
  (nec5-bs2) names one. The feature's reach is 9 (2026-12-26), every
  level bs2 runs on, and it is on by default since 2026-12-27, so a release
  build runs it with the variable unset (EXE_FEATURES): it answers every
  deck as its launcher does with the variable unset, on (1) and off (0),
  byte for byte under the time mask (bytes on Linux; the standalone jobs
  hold the other platforms, tests/test_standalone_nopython.py), line 2
  naming neither the feature nor an "uncertified" note in any case, as the
  launcher's; unset is on; and its answer moves on exactly the decks where
  the launcher's does. An sse2 build is compared with the launcher forced to
  sse2 (MOMWIRE_FORCE_VARIANT).
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from momwire import _accel, _features

ROOT = Path(__file__).resolve().parents[1]
ENV = "MOMWIRE_X_BEND_EXACT_KERNEL"
FEATURES = ["bend_exact_kernel"]
DIRS = (
    ROOT / "tests" / "data" / "bs2_bend_exact_kernel_2497",
    ROOT / "tests" / "fixtures" / "stable_path_bends_2494",
    ROOT / "tests" / "data" / "bend_exact_kernel_exe_2494",
)
ALL_DECKS = sorted(p for d in DIRS for p in d.glob("*.nec"))
# The in-process gate's decks: every deck the NEC-4.2 slot serves at up to
# 150 segments (the B / Bh loops are GA 360, which the slot stops on, and
# invvee_ground is GN 0, which it does not print), so the lane stays short;
# the executables take every deck.
INPROC = (
    [
        ROOT / "tests" / "data" / "bs2_bend_exact_kernel_2497" / n
        for n in (
            "D_a0.01_n16.nec",
            "D_a0.01_n48.nec",
            "D_a0.003_n144.nec",
            "P_corner_a0.01_k3.nec",
            "P_corner_a0.01_k9.nec",
            "P_mid_a0.01_k9.nec",
            "P_corner_a0.003_k9.nec",
        )
    ]
    + [
        ROOT / "tests" / "fixtures" / "stable_path_bends_2494" / n
        for n in ("arc_16gon.nec", "helix_2turn.nec", "square_loop.nec")
    ]
    + sorted((ROOT / "tests" / "data" / "bend_exact_kernel_exe_2494").glob("*.nec"))
)
# Where the correction acts on the NEC-4.2 slot (pairs taken, the kernel
# on): every in-process deck but the buried one (Python steps aside) and the
# 3 mm 12-gon at 9 segments a side (h/a 3.1: "auto" leaves the kernel off).
ACTS = {p.name for p in INPROC} - {
    "buried_bent_radials.nec",
    "P_corner_a0.003_k9.nec",
}
ZTOL = 1e-13

acc = _accel.acc
pytestmark = [
    pytest.mark.reach(9),
    pytest.mark.skipif(
        sys.version_info < (3, 12),
        reason="the reader copies CPython 3.12's float rules",
    ),
]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load(
    "core_split_nec4_run_compare_2494",
    ROOT / "scripts" / "core_split" / "nec4_run_compare.py",
)


def test_the_decks_are_there():
    assert len(ALL_DECKS) == 40 + 4 + 4, len(ALL_DECKS)
    assert all(p.exists() for p in INPROC)


# ---- the C++ route in process ------------------------------------------------


def _blas():
    if acc is None or not hasattr(acc, "bspline_nec4_printout"):
        pytest.skip("needs the extension's bspline_nec4_printout hook")
    try:
        return rc.blas_addresses("bs2")
    except (IndexError, AttributeError, OSError):
        pytest.skip("no bundled OpenBLAS beside numpy / SciPy (not a wheel install)")


def _cxx(text, features, blas):
    # line 2's tail as Python composes it (`_printout.engine_stamp`)
    version, variant, overlay = rc.pc.stamp()
    tail = _features.stamp(solver=_features.basis_solver("bs2"))
    marker = " ".join(part for part in (overlay, tail) if part)
    return acc.bspline_nec4_printout(
        text.encode("latin-1"),
        blas,
        version,
        variant,
        marker,
        arrays=True,
        features=features,
    )


def _equal(py, cxx):
    a, na = rc.mask(py)
    b, nb = rc.mask(cxx)
    assert rc.first_difference(a, b) is None, rc.first_difference(a, b)
    assert na == nb, (na, nb)


def _zs(solves):
    return [np.asarray(s[0], dtype=complex) for s in solves]


def _rel(a, b, scale) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(scale)))


@pytest.mark.parametrize("deck", INPROC, ids=lambda p: p.stem)
def test_the_cxx_slot_answers_as_python_on_and_off(deck, monkeypatch):
    blas = _blas()
    text = deck.read_text(encoding="latin-1")
    monkeypatch.setenv(ENV, "0")
    py_off, py_off_s = rc.py_arrays(text)
    ok, cxx_off, cxx_off_s = _cxx(text, ["-bend_exact_kernel"], blas)
    assert ok, cxx_off
    _equal(py_off, cxx_off)
    monkeypatch.setenv(ENV, "1")
    py_on, py_on_s = rc.py_arrays(text)
    ok, cxx_on, cxx_on_s = _cxx(text, FEATURES, blas)
    assert ok, cxx_on
    # on by default (2026-12-27): line 2 names it in neither case
    assert "bend_exact_kernel" not in py_on.split("\n")[1], py_on.split("\n")[1]
    assert "bend_exact_kernel" not in py_off.split("\n")[1], py_off.split("\n")[1]
    assert py_on.split("\n")[1] == cxx_on.split("\n")[1]
    _equal(py_on, cxx_on)
    # the default, nothing asked of either: the on bytes
    monkeypatch.delenv(ENV)
    py_dflt, _s = rc.py_arrays(text)
    ok, cxx_dflt, _s = _cxx(text, [], blas)
    assert ok, cxx_dflt
    _equal(py_dflt, py_on)
    _equal(cxx_dflt, cxx_on)
    assert len(py_on_s) == len(cxx_on_s) == len(py_off_s) == len(cxx_off_s) >= 1
    for zp, zc, zpo, zco in zip(
        _zs(py_on_s), _zs(cxx_on_s), _zs(py_off_s), _zs(cxx_off_s), strict=True
    ):
        assert _rel(zc, zp, zp) <= ZTOL, _rel(zc, zp, zp)
        # the correction is Python's: on minus off, side by side
        assert _rel(zc - zco, zp - zpo, zp) <= ZTOL
        moved = _rel(zc, zco, zco)
        if deck.name in ACTS:
            assert moved > 1e-4, moved
        else:
            assert moved == 0.0, moved


SWEEP_STEPS = 7


def _sweep_deck(radius: float) -> str:
    """The 90-degree V of D_a0.01_n48 at `radius` (a geometry no other test
    plans) over a 7-step FR."""
    text = (
        ROOT / "tests" / "data" / "bs2_bend_exact_kernel_2497" / "D_a0.01_n48.nec"
    ).read_text(encoding="latin-1")
    out = []
    for line in text.splitlines():
        if line.startswith("GW"):
            head, _, _ = line.rpartition(" ")
            line = f"{head} {radius!r}"
        elif line.startswith("FR"):
            line = f"FR 0 {SWEEP_STEPS} 0 0 300.0 3.0"
        out.append(line)
    return "\n".join(out) + "\n"


def test_a_sweep_builds_the_cxx_plan_once():
    blas = _blas()
    if not hasattr(acc, "bend_bs2_plan_counts"):
        pytest.skip("needs the extension's bend_bs2_plan_counts")
    b0, f0 = acc.bend_bs2_plan_counts()
    ok, out, solves = _cxx(_sweep_deck(0.0100000037), FEATURES, blas)
    assert ok, out
    assert len(solves) == SWEEP_STEPS
    b1, f1 = acc.bend_bs2_plan_counts()
    assert (b1 - b0, f1 - f0) == (1, SWEEP_STEPS - 1)


# ---- the executables -----------------------------------------------------------

FILL = re.compile(rb"^( {24}FILL=)[ 0-9.]{9}( SEC\.,  FACTOR=)[ 0-9.]{9}( SEC\.)$")
RUN_TIME = re.compile(rb"^( RUN TIME =)[ 0-9.]{10}$")
STAMP = b"+bend_exact_kernel"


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


def _exes():
    out = []
    nec42 = os.environ.get("MOMWIRE_NEC42_STANDALONE_EXE")
    if nec42:
        out.append(pytest.param(nec42, "momwire-nec42", id="nec42-bs2"))
    nec5 = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
    if nec5 and os.environ.get("MOMWIRE_STANDALONE_BASIS") == "bs2":
        out.append(pytest.param(nec5, "momwire-nec5-bs2", id="nec5-bs2"))
    return out or [
        pytest.param(
            None,
            None,
            marks=pytest.mark.skip(reason="no bs2 standalone executable named"),
            id="none",
        )
    ]


# A private resident server per module and variant (one started by another
# environment would answer with that environment's features or variant).
_RUNTIME = tempfile.mkdtemp(prefix="mw-bend-exe-")
_VARIANT: dict[str, str] = {}


def _variant(exe, tmp_path) -> str:
    """The executable's accelerator variant, from its line 2."""
    if exe not in _VARIANT:
        out = tmp_path / "variant.out"
        r = subprocess.run(
            [exe, str(ALL_DECKS[0]), str(out)],
            env=_env(exe, None),
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0, r
        _VARIANT[exe] = out.read_bytes().split(b"\n")[1].split()[3].decode()
    return _VARIANT[exe]


def _env(exe, state, variant=None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOMWIRE_X_")}
    env.update(
        MOMWIRE_THREADS="1",
        MOMWIRE_PORTAL_RUNTIME_DIR=os.path.join(_RUNTIME, variant or "native"),
        MOMWIRE_BELOW_ANCHORS="off",
    )
    if variant == "sse2":
        env["MOMWIRE_FORCE_VARIANT"] = "sse2"
    if state is not None:
        env[ENV] = state
    return env


def _run(prog, deck, out, state, variant=None):
    return subprocess.run(
        [prog, str(deck), str(out)],
        env=_env(prog, state, variant),
        capture_output=True,
        check=False,
    )


def _launcher(name):
    found = shutil.which(name) or str(Path(sys.executable).parent / name)
    assert Path(found).exists(), found
    return found


@pytest.mark.parametrize(("exe", "launcher"), _exes())
def test_a_release_executable_runs_the_variable(exe, launcher, tmp_path):
    """Reach 9, on by default (2026-12-27): the variable unset, on or off,
    the executable answers (exit 0, a printout), line 2 naming neither the
    feature nor an "uncertified" note."""
    for state in (None, "1", "0"):
        out = tmp_path / f"probe{state}.out"
        r = _run(exe, ALL_DECKS[0], out, state)
        assert (r.returncode, r.stdout, r.stderr) == (0, b"", b""), (state, r)
        line2 = out.read_bytes().split(b"\n")[1].rstrip(b"\r")
        assert STAMP not in line2 and b"uncertified" not in line2, (state, line2)


@pytest.mark.parametrize(
    "deck", ALL_DECKS, ids=lambda p: f"{p.parent.name[:8]}-{p.stem}"
)
@pytest.mark.parametrize(("exe", "launcher"), _exes())
def test_the_executable_answers_as_its_launcher(exe, launcher, deck, tmp_path):
    variant = _variant(exe, tmp_path)
    body = {}
    for state in (None, "1", "0"):
        got, want = tmp_path / f"exe{state}.out", tmp_path / f"launcher{state}.out"
        r = _run(exe, deck, got, state, variant)
        assert (r.returncode, r.stdout) == (0, b""), r
        q = _run(_launcher(launcher), deck, want, state, variant)
        assert (q.returncode, q.stdout) == (0, b""), q
        a, b = got.read_bytes(), want.read_bytes()
        assert b"not served by this build" not in a
        line2 = a.split(b"\n")[1].rstrip(b"\r")
        # on by default inside the reach: named in no case, never uncertified
        assert b"bend_exact_kernel" not in line2, line2
        assert b"uncertified" not in line2, line2
        assert _mask(a) == _mask(b)
        body[state] = (_mask(a).split(b"\n")[2:], _mask(b).split(b"\n")[2:])
    # unset is on, on both sides
    assert body[None] == body["1"]
    # the route ran wherever Python's did: on against off moves the
    # executable's printout on exactly the decks it moves the launcher's
    exe_moved = body["1"][0] != body["0"][0]
    py_moved = body["1"][1] != body["0"][1]
    assert exe_moved == py_moved


PLANS = re.compile(rb"^cxx: bend_exact_kernel plans built (\d+), found (\d+)$", re.M)


@pytest.mark.parametrize(("exe", "launcher"), _exes())
def test_the_executable_builds_a_sweeps_plan_once(exe, launcher, tmp_path):
    # the variable unset: on by default (2026-12-27)
    deck = tmp_path / "sweep.nec"
    deck.write_text(_sweep_deck(0.01), encoding="latin-1")
    env = dict(_env(exe, None), MW_EXE_TIMES="1")
    r = subprocess.run(
        [exe, str(deck), str(tmp_path / "sweep.out")],
        env=env,
        capture_output=True,
        check=False,
    )
    assert r.returncode == 0, r
    m = PLANS.findall(r.stderr.replace(b"\r", b""))
    assert m == [(b"1", str(SWEEP_STEPS - 1).encode())], r.stderr


@pytest.mark.parametrize(("exe", "launcher"), _exes())
def test_the_variable_at_0_builds_no_plan(exe, launcher, tmp_path):
    """MOMWIRE_X_BEND_EXACT_KERNEL=0 withdraws the default: no plan built."""
    deck = tmp_path / "sweep.nec"
    deck.write_text(_sweep_deck(0.01), encoding="latin-1")
    env = dict(_env(exe, "0"), MW_EXE_TIMES="1")
    r = subprocess.run(
        [exe, str(deck), str(tmp_path / "sweep.out")],
        env=env,
        capture_output=True,
        check=False,
    )
    assert r.returncode == 0, r
    m = PLANS.findall(r.stderr.replace(b"\r", b""))
    assert m == [(b"0", b"0")], r.stderr
