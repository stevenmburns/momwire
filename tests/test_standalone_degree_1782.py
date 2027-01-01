"""The no-Python B-spline executables' run-time degree (momwire#1782).

`--basis bs1|bs2|bs3`, or MOMWIRE_BSPLINE_BASIS, tells a B-spline executable
which of the roster's `BSplineSolver` rows to answer as. Held here:

- the roster's own rows: bs1 and bs3 are degree 1 and 3, each a launcher on
  every dialect;
- Python's degree-3 fill on the C++ assemblers, which is the route the
  executables have, against the numpy twin it used to take;
- the NEC-4.2 route in process (`bspline_nec4_printout(basis=...)`): each
  degree's printout is `_nec4.render`'s, byte for byte under the mask of the
  two measured-time lines, and is not bs2's;
- the executables themselves, when MOMWIRE_NEC42_STANDALONE_EXE (nec42-bs2)
  or MOMWIRE_RAZOR2P_STANDALONE_EXE with MOMWIRE_STANDALONE_BASIS=bs2
  (nec5-bs2) names one: both spellings of the setting, their precedence, the
  `-version` line, and what an unknown name answers.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _accel, bspline
from momwire.bspline import BSplineSolver
from momwire.deck import BASES

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
DEGREES = {"bs1": 1, "bs2": 2, "bs3": 3}
ENV = "MOMWIRE_BSPLINE_BASIS"
acc = _accel.acc


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load(
    "core_split_nec4_run_compare_1782",
    ROOT / "scripts" / "core_split" / "nec4_run_compare.py",
)

# --- the roster ------------------------------------------------------------------


@pytest.mark.parametrize("basis", DEGREES)
def test_each_degree_is_a_roster_row_and_a_launcher(basis):
    cls, kwargs = BASES[basis]
    assert cls is BSplineSolver
    assert kwargs.get("degree", 2) == DEGREES[basis]
    # the exact kernel was never gated off degree 2, so only bs2 binds it
    assert ("exact_kernel" in kwargs) == (basis == "bs2")
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    for dialect in ("nec5", "nec42", "nec2c", "nec2d"):
        assert f"momwire-{dialect}-{basis}" in scripts


# --- Python's degree-3 fill on the C++ assemblers --------------------------------

LAM = 10.0
H_DIPOLE = dict(
    n_per_edge_per_wire=[[41]],
    feeds=[(0, 2.4, 1.0)],
    wavelength=LAM,
    wire_radius=0.005,
)


def _dipole(z, **kw):
    return dict(H_DIPOLE, wires=[np.array([[0, -2.4, z], [0, 2.4, z]])], **kw)


SOIL = dict(ground_z=0.0, ground_eps=(13.0, 0.005))
DEGREE3 = {
    "free": _dipole(3.0),
    "extended kernel": _dipole(3.0, extended_kernel=True),
    "PEC": _dipole(3.0, ground_z=0.0),
    "reflection coefficient": _dipole(1.0, **SOIL),
    "Sommerfeld": _dipole(1.0, **SOIL, ground_model="sommerfeld"),
    "buried": _dipole(-0.3, **SOIL, ground_model="sommerfeld"),
}


@pytest.mark.skipif(acc is None, reason="needs the C++ accelerators")
@pytest.mark.parametrize("deck", DEGREE3)
def test_degree_3_assembles_as_the_numpy_twin(deck, monkeypatch):
    """`_BSPLINE_ASSEMBLE_ACCEL_MAX_D` rose from 2 to 3: the C++ assemblers
    against the numpy route degree 3 used to take. Measured 5e-15 to 1.1e-13
    relative in the driving-point impedance."""
    assert bspline._BSPLINE_ASSEMBLE_ACCEL_MAX_D == acc.BSPLINE_MOMENT_MAX_D == 3
    z = {}
    for bound in (2, 3):
        monkeypatch.setattr(bspline, "_BSPLINE_ASSEMBLE_ACCEL_MAX_D", bound)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z[bound] = np.ravel(
                BSplineSolver(degree=3, **DEGREE3[deck]).compute_impedance()[0]
            )[0]
    assert abs(z[3] - z[2]) <= 1e-11 * abs(z[2])


# --- the NEC-4.2 route in process ------------------------------------------------


def _deck(geometry: str, ground: str) -> str:
    return "\n".join(
        ["CM degree", "CE", *geometry.split("\n"), ground]
        + ["EX 0 1 11 0 1 0", "FR 0 1 0 0 14 0", "RP 0 7 1 1000 0 0 15 0", "EN", ""]
    )


DIPOLE = "GW 1 21 0 -5.1 {z} 0 5.1 {z} 0.001"
BENT = "GW 1 21 0 -5.1 10 0 0 10 0.001\nGW 2 21 0 0 10 2 3 12 0.001"
DECKS = {
    "free": _deck(DIPOLE.format(z=10) + "\nGE 0", "GN -1"),
    "bent": _deck(BENT + "\nGE 0", "GN -1"),
    "PEC": _deck(DIPOLE.format(z=5) + "\nGE 1", "GN 1"),
    "Sommerfeld": _deck(DIPOLE.format(z=5) + "\nGE 0", "GN 2 0 0 0 13 0.005"),
    "buried": _deck(DIPOLE.format(z=-0.2) + "\nGE -1", "GN 2 0 0 0 13 0.005"),
    # a crossing wire beside a one-segment wire, the last of the deck, with two
    # free ends: no basis function at degree 1, where the field blocks' segment
    # map was sized by the supports alone and Python raised IndexError
    "crossing and a wire with no basis": _deck(
        "GW 1 21 0 0 0 0 0 10 0.001\nGW 2 6 0 0 0 0 0 -1 0.001\n"
        "GW 99 1 9 9 9 9 9 9.1 0.001\nGE -1",
        "GN 2 0 0 0 13 0.005",
    ),
}


def _blas():
    if acc is None or not hasattr(acc, "bspline_nec4_printout"):
        pytest.skip("needs the extension's bspline_nec4_printout hook")
    try:
        return rc.blas_addresses("bs2")
    except (IndexError, AttributeError, OSError):
        pytest.skip("no bundled OpenBLAS beside numpy / SciPy (not a wheel install)")


def _unstamped(printout: str, basis: str) -> str:
    """The printout with line 2's basis name blanked: what moved besides it."""
    lines = rc.mask(printout)[0].split("\n")
    assert f" {basis} " in lines[1] + " ", lines[1]
    lines[1] = ""
    return "\n".join(lines)


@pytest.mark.parametrize("deck", DECKS)
def test_the_nec42_route_answers_each_degree_as_python(deck, monkeypatch):
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    blas = _blas()
    bodies = {}
    for basis in DEGREES:
        ok, cxx = rc.cxx_printout(DECKS[deck], acc, blas, basis)
        assert ok, cxx
        py = rc.py_printout(DECKS[deck], basis)
        assert "NEC ERROR" not in py, py
        a, na = rc.mask(py)
        b, nb = rc.mask(cxx)
        assert rc.first_difference(a, b) is None, rc.first_difference(a, b)
        assert na == nb
        bodies[basis] = _unstamped(cxx, basis)
    # each degree answered as itself: three solves, three printouts
    assert len(set(bodies.values())) == 3


def test_the_nec42_route_declines_a_name_that_is_no_degree():
    version, variant, marker = rc.pc.stamp()
    for name in ("bs4", "bs", "razor2p", ""):
        ok, why, _solves = acc.bspline_nec4_printout(
            DECKS["free"].encode(), _blas(), version, variant, marker, basis=name
        )
        assert not ok and f"'{name}' is not a B-spline basis" in why, (name, why)


# --- the executables -------------------------------------------------------------


def _exes():
    nec42 = os.environ.get("MOMWIRE_NEC42_STANDALONE_EXE")
    if nec42:
        yield "nec42", nec42
    nec5 = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
    if nec5 and os.environ.get("MOMWIRE_STANDALONE_BASIS") == "bs2":
        yield "nec5", nec5


EXES = dict(_exes())
needs_exe = pytest.mark.skipif(
    not EXES,
    reason="neither MOMWIRE_NEC42_STANDALONE_EXE nor MOMWIRE_RAZOR2P_STANDALONE_EXE "
    "(with MOMWIRE_STANDALONE_BASIS=bs2) names a B-spline executable",
)
each_exe = pytest.mark.parametrize("dialect", EXES or ["none"])
EXE_DECK = {
    "nec5": FIXTURES / "nec5_short_cards",
    "nec42": FIXTURES / "eznec_nec42" / "0224_dipole-ex0.nec",
    "none": None,
}


def _first_deck(path: Path) -> Path:
    if path.is_file():
        return path
    return sorted(p for p in path.iterdir() if p.suffix.lower() in (".nec", ".deck"))[0]


def _run(dialect, argv, tmp_path, name="out", basis_env=None):
    env = {k: v for k, v in os.environ.items() if k != ENV}
    env.update(MOMWIRE_THREADS="1", MOMWIRE_BELOW_ANCHORS="off")
    if basis_env is not None:
        env[ENV] = basis_env
    out = tmp_path / name
    argv = [str(out) if a is Ellipsis else str(a) for a in argv]
    r = subprocess.run([EXES[dialect], *argv], env=env, capture_output=True)
    return r, out.read_text("latin-1") if out.exists() else None


def _python(dialect, deck: Path, basis):
    from momwire.dropin.nec5 import _shell

    kw = {"basis": basis} | ({"dialect": "nec4"} if dialect == "nec42" else {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        text = _shell.render_files(deck.read_text("latin-1"), **kw)[0]
    return _shell.printout_bytes(text).decode("latin-1")


def _masked(printout):
    return rc.mask(printout.replace("\r\n", "\n"))[0]


@needs_exe
@each_exe
def test_both_spellings_answer_each_degree_as_python(dialect, tmp_path, monkeypatch):
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(var) != "1":
            pytest.skip(f"{var}=1 is needed: the printouts are compared byte for byte")
    monkeypatch.setenv("MOMWIRE_BELOW_ANCHORS", "off")
    deck = _first_deck(EXE_DECK[dialect])
    plain = _run(dialect, [deck, ...], tmp_path, "plain")[1]
    assert _masked(plain) == _masked(_python(dialect, deck, "bs2"))
    bodies = set()
    for basis in DEGREES:
        want = _masked(_python(dialect, deck, basis))
        flag = _run(dialect, ["--basis", basis, deck, ...], tmp_path, "flag")[1]
        glued = _run(dialect, [deck, ..., f"--basis={basis}"], tmp_path, "glued")[1]
        var = _run(dialect, [deck, ...], tmp_path, "var", basis_env=basis)[1]
        assert _masked(flag) == want
        assert _masked(glued) == want
        assert _masked(var) == want
        bodies.add(_unstamped(flag.replace("\r\n", "\n"), basis))
    assert len(bodies) == 3


@pytest.mark.skipif("nec5" not in EXES, reason="needs the nec5-bs2 executable")
def test_a_deck_with_no_basis_function_answers_as_python(tmp_path):
    """One one-segment wire at degree 1: an empty matrix, which SciPy factors
    and LAPACK's own xGETRF refuses (its LDA would be 0)."""
    deck = tmp_path / "empty.nec"
    deck.write_text(
        "CM empty\nCE\nGW 1 1 2.1 -0.1 0 0 0 -1e-09 1e-3\nGE 1\nGN -1\n"
        "FR 0 1 0 0 14\nEX 0 1 1 0 1 0\nXQ\nEN\n"
    )
    out = _run("nec5", ["--basis", "bs1", deck, ...], tmp_path)[1]
    assert "NEC ERROR" not in out, out
    assert _masked(out) == _masked(_python("nec5", deck, "bs1"))


@needs_exe
@each_exe
def test_the_command_line_wins_and_a_blank_variable_is_unset(dialect, tmp_path):
    deck = _first_deck(EXE_DECK[dialect])
    for argv, var, basis in (
        (["--basis", "bs1", deck, ...], "bs3", "bs1"),
        (["--basis", "bs2", deck, ...], "nonsense", "bs2"),
        ([deck, ...], "  ", "bs2"),
        ([deck, ...], " BS3 ", "bs3"),
    ):
        out = _run(dialect, argv, tmp_path, basis_env=var)[1]
        assert f" {basis} " in out.splitlines()[1], (argv, var)
        assert "NEC ERROR" not in out


@needs_exe
@each_exe
def test_the_version_line_names_the_degree(dialect, tmp_path):
    for argv, var, basis in (
        (["-version"], None, "bs2"),
        (["--basis", "bs1", "-version"], None, "bs1"),
        (["-version", "--basis=bs3"], None, "bs3"),
        (["-version"], "bs1", "bs1"),
    ):
        r, _ = _run(dialect, argv, tmp_path, basis_env=var)
        assert r.returncode == 0 and not r.stderr
        assert f" momwire-{dialect}-{basis}-standalone-" in r.stdout.decode()


@needs_exe
@each_exe
@pytest.mark.parametrize("name", ["bs4", "bs", "2", "razor2p", "bspline", ""])
def test_an_unknown_degree_is_refused_by_name(dialect, name, tmp_path):
    """In the printout where a deck's answer would be (never bs2's), and by a
    failing status at `-version`; a .GMO is not written beside a refusal."""
    deck = _first_deck(EXE_DECK[dialect])
    want = (
        f"basis '{name}' (--basis) is not one this executable answers; "
        "choices: bs1, bs2, bs3"
    )
    r, out = _run(dialect, ["--basis", name, deck, ...], tmp_path)
    assert r.returncode == 0
    assert f"NEC ERROR - {want}" in out
    assert "ANTENNA INPUT PARAMETERS" not in out and " bs2 " not in out.splitlines()[1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]
    r, _ = _run(dialect, ["--basis", name, "-version"], tmp_path)
    assert (r.returncode, r.stdout) == (2, b"")
    assert r.stderr.decode().strip() == want
    if name:
        out = _run(dialect, [deck, ...], tmp_path, "var", basis_env=name)[1]
        assert f"basis '{name}' ({ENV}) is not one" in out


@needs_exe
@each_exe
def test_the_streaming_call_takes_the_degree(dialect, tmp_path):
    deck = _first_deck(EXE_DECK[dialect]).read_bytes()
    env = {k: v for k, v in os.environ.items() if k != ENV}
    for basis in (*DEGREES, "bs9"):
        r = subprocess.run(
            [EXES[dialect], "--basis", basis, "-", "-"],
            input=deck,
            env=env,
            capture_output=True,
        )
        assert r.returncode == 0
        out = r.stdout.decode("latin-1")
        assert f" {basis} " in out.splitlines()[1]
        assert ("is not one this executable answers" in out) == (basis == "bs9")
