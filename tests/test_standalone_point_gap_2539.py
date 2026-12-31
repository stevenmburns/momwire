"""The no-Python executables print the point-gap advisory their launchers print
(momwire#2539; the advisory itself is momwire#2496's `PointGapConvention`,
tests/test_point_gap_convention_2496.py).

Each executable named in the environment (the variables the other standalone
modules read) is run beside its own launcher on invented decks, and the two
stderrs must be the same bytes: the same text, under the same divider, as many
times, and silent where the launcher is. Every firing case also asserts that
the launcher spoke and every silent one that it did not, so no case passes on
two empty streams by accident. The answers are held in the same runs: stdout,
the printout file and the exit code are the launcher's, and the executable's
do not depend on whether the advisory was shown.

What a launcher prints, and when:

- the NEC-5 and NEC-4.2 launchers, and the NEC-2 one's `in out` and `- -`
  forms: nothing unless MOMWIRE_ADVISORIES asks (`deck`, or `all`, which
  repeats a repeated line), then `PointGapConvention: <text>` under a line
  naming the deck, or the structure of the stream;
- the NEC-2 launcher on bare stdin, which is SimNEC's call: always, each text
  once a process, by the interpreter's own warning display. That display puts
  the warning's source location in front (the launcher script's path and line
  number) and echoes that source line after. An executable has no script, so
  it prints the same `PointGapConvention: <text>` line without them;
  `without_location` removes the location, and nothing else, from the
  launcher's before the comparison.

Two other advisories a launcher raises on these decks are not in the
executables (razor2p's note on its own mesh class, and the reduced kernel of
a deck with every wire buried). They are kept from being raised, by Python's
own PYTHONWARNINGS in the launcher's environment, rather than cut out of what
it printed: the divider and the byte cap are then compared whole. One test
leaves them in.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pytest
from _standalone_point_gap import advisories, without_location

_RAZOR = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
_RAZOR_BASIS = os.environ.get("MOMWIRE_STANDALONE_BASIS", "razor2p")


@dataclass(frozen=True)
class Build:
    exe: str
    launcher: str
    dialect: str
    # Radii in metres, a part in 1000 or less apart, that straddle the 2 % bar on
    # the 21-segment dipole below in this launcher's own answer.
    under: float
    over: float

    @property
    def id(self) -> str:
        return self.launcher.removeprefix("momwire-")


BUILDS = [
    b
    for b in (
        Build(
            _RAZOR or "",
            f"momwire-nec5-{_RAZOR_BASIS}",
            "nec5",
            *((0.002881, 0.002882) if _RAZOR_BASIS == "bs2" else (0.003093, 0.003094)),
        ),
        Build(
            os.environ.get("MOMWIRE_NEC42_STANDALONE_EXE", ""),
            "momwire-nec42",
            "nec4",
            0.002935,
            0.002936,
        ),
        Build(
            os.environ.get("MOMWIRE_NEC42_SIN_STANDALONE_EXE", ""),
            "momwire-nec42-sinusoidal",
            "nec4",
            0.002930,
            0.002931,
        ),
        Build(
            os.environ.get("MOMWIRE_NEC2C_SIN_STANDALONE_EXE", ""),
            "momwire-nec2c-sinusoidal",
            "nec2",
            0.002864,
            0.002866,
        ),
    )
    if b.exe
]

pytestmark = pytest.mark.skipif(
    not BUILDS, reason="no variable names a built standalone executable"
)


@pytest.fixture(params=BUILDS or [None], ids=lambda b: b.id if b else "none")
def build(request) -> Build:
    return request.param


# --------------------------------------------------------------------------
# Invented decks
# --------------------------------------------------------------------------


def _deck(wires, ex, *, end="GE 0", ground="", freq="0 1 0 0 300.0 0", close="EN"):
    ground = ground and ground + "\n"
    return (
        f"CM invented deck (momwire#2539)\nCE\n{wires}\n{end}\n{ground}"
        f"FR {freq}\n{ex}\nXQ\n{close}\n"
    )


def _dipole(radius, freq="0 1 0 0 300.0 0", close="EN"):
    return _deck(
        f"GW 1 21 0 0 -0.25 0 0 0.25 {radius!r}",
        "EX 0 1 11 0 1.0 0",
        freq=freq,
        close=close,
    )


def _three_feeds(radii):
    """Three parallel dipoles, a source on each."""
    wires = "\n".join(
        f"GW {t} 21 {0.4 * t} 0 -0.25 {0.4 * t} 0 0.25 {a!r}"
        for t, a in enumerate(radii, 1)
    )
    return _deck(wires, "\n".join(f"EX 0 {t} 11 0 1.0 0" for t in (1, 2, 3)))


def _monopole(radius, dialect):
    """Base fed on a perfect ground: the coefficient is 8, not 4."""
    return _deck(
        f"GW 1 15 0 0 0 0 0 0.25 {radius!r}",
        f"EX 0 1 {-1 if dialect == 'nec5' else 1} 0 1.0 0",
        end="GE 1",
        ground="GN 1",
    )


def _low_dipole(z, radius, ground):
    return _deck(
        f"GW 1 21 0 -0.25 {z} 0 0.25 {z} {radius!r}",
        "EX 0 1 11 0 1.0 0",
        end="GE -1",
        ground=ground,
    )


# --------------------------------------------------------------------------
# The two sides
# --------------------------------------------------------------------------

_RUNTIME = [tempfile.mkdtemp(prefix="mw-point-gap-exe-") for _ in range(2)]


# What the launchers raise here beside the point-gap advisory, by the start of
# its text.
_NOT_CARRIED = (
    "razor2p is first order in the far mesh",
    "basis 'razor2p'",
    "basis 'bs2'",
    "basis 'sinusoidal'",
)


def _env(mode, threads="1") -> dict:
    env = dict(
        os.environ,
        MOMWIRE_THREADS=threads,
        MOMWIRE_BELOW_ANCHORS="off",
    )
    env.pop("MOMWIRE_ADVISORIES", None)
    if mode is not None:
        env["MOMWIRE_ADVISORIES"] = mode
    return env


def _launcher(build) -> str:
    found = shutil.which(build.launcher) or str(
        Path(sys.executable).parent / build.launcher
    )
    assert Path(found).exists(), found
    return found


_EOL = os.linesep.encode()
# The measured times of the NEC-4.2 and NEC-2 printouts.
_TIMES = re.compile(rb"(FILL[:=] *|FACTOR[:=] *|RUN TIME = *)[0-9.]+")


# Byte for byte on Linux. Elsewhere the two sides' compilers differ and the
# fixture gates hold the answers within a tolerance (exe_compare.py --rtol).
_EXACT = sys.platform == "linux"


def _answer(raw: bytes) -> bytes:
    return _TIMES.sub(rb"\1<t>", raw)


def _pair(
    build,
    argv,
    tmp_path,
    *,
    mode="deck",
    stdin=b"",
    files=None,
    threads="1",
    all_advisories=False,
):
    """``(exe, launcher)`` runs of one command line in directories of their
    own, their answers already held equal."""
    runs, dirs = [], []
    for name, prog in (("exe", build.exe), ("launcher", _launcher(build))):
        d = tmp_path / name
        d.mkdir(parents=True)
        for f, text in (files or {}).items():
            (d / f).write_text(text)
        env = _env(mode, threads)
        if name == "launcher":
            # each setting its own warm server, spawned with this environment
            env["MOMWIRE_PORTAL_RUNTIME_DIR"] = _RUNTIME[all_advisories]
            if not all_advisories:
                env["PYTHONWARNINGS"] = ",".join(f"ignore:{t}" for t in _NOT_CARRIED)
        runs.append(
            subprocess.run(
                [prog, *argv],
                input=stdin,
                cwd=d,
                env=env,
                capture_output=True,
                timeout=600,
            )
        )
        dirs.append(d)
    exe, ref = runs
    assert b"not served by this build" not in exe.stdout
    assert exe.returncode == ref.returncode == 0, (exe, ref)
    assert not _EXACT or _answer(exe.stdout) == _answer(ref.stdout)
    for p in dirs[1].iterdir():
        made = (dirs[0] / p.name).read_bytes()
        assert b"not served by this build" not in made
        assert b"point-gap" not in made
        assert not _EXACT or _answer(made) == _answer(p.read_bytes()), p.name
    return exe, ref


def _file(build, text, tmp_path, *, mode="deck", **kw):
    """The file form's stderr, both sides': the same bytes."""
    exe, ref = _pair(
        build, ["d.nec", "d.out"], tmp_path, mode=mode, files={"d.nec": text}, **kw
    )
    assert (tmp_path / "exe" / "d.out").stat().st_size > 0
    assert exe.stderr == ref.stderr, (exe.stderr, ref.stderr)
    return advisories(ref.stderr)


# --------------------------------------------------------------------------
# The rule, in the file form every executable has
# --------------------------------------------------------------------------


def test_a_thick_dipole_fires_with_the_launchers_bytes(build, tmp_path):
    (line,) = _file(build, _dipole(0.01), tmp_path)
    assert b"radius 10 mm" in line and b"at 300 MHz" in line
    assert b"4 w eps0 a" in line and b"momwire#2496" in line


def test_the_threaded_copy_fires_too(build, tmp_path):
    """Every executable holds the cores twice, each with a ledger of its own;
    MOMWIRE_THREADS=1 above runs the serial copy."""
    assert len(_file(build, _dipole(0.01), tmp_path, threads="2")) == 1


def test_the_bar_is_the_launchers(build, tmp_path):
    """A step of radius of 2 microns at most crosses 2 %."""
    assert _file(build, _dipole(build.under), tmp_path / "under") == []
    (line,) = _file(build, _dipole(build.over), tmp_path / "over")
    assert b"moves Z by about 2 %" in line


def test_a_thin_dipole_is_silent(build, tmp_path):
    assert _file(build, _dipole(0.001), tmp_path) == []


@pytest.mark.parametrize(
    ("radii", "worst", "others"),
    [
        ((0.004, 0.01, 0.0005), 2, b" 1 other point-gap feed does the same."),
        ((0.006, 0.005, 0.01), 3, b" 2 other point-gap feeds do the same."),
    ],
    ids=["one thin", "all thick"],
)
def test_the_worst_of_several_gaps_is_named(build, radii, worst, others, tmp_path):
    (line,) = _file(build, _three_feeds(radii), tmp_path)
    assert f"tag {worst}".encode() in line
    assert others in line


def test_a_sweep_fires_once_at_its_first_firing_frequency(build, tmp_path):
    """The bar falls inside the sweep: 280 MHz, near resonance, is silent."""
    text = _dipole(0.0032, freq="0 4 0 0 280.0 20.0")
    (line,) = _file(build, text, tmp_path)
    assert b"at 280 MHz" not in line and b"at 340 MHz" not in line
    out = (tmp_path / "exe" / "d.out").read_bytes()
    assert out.count(b"ANTENNA INPUT PARAMETERS") == 4


def test_a_base_feed_on_a_perfect_ground_reads_the_image(build, tmp_path):
    (line,) = _file(build, _monopole(0.004, build.dialect), tmp_path)
    assert b"8 w eps0 a" in line and b"base feed on a perfect ground" in line


def test_a_buried_feed_reads_the_soils_permittivity(build, tmp_path):
    if build.dialect == "nec2":
        pytest.skip("NEC-2 has no wire below the ground")
    # the conductivity is large enough to show in |eps_r|
    text = _low_dipole(-0.5, 0.001, "GN 2 0 0 0 10.0 0.1")
    (line,) = _file(build, text, tmp_path)
    assert b"It is buried" in line and b"|eps_r| 11.7" in line


def test_the_line_among_the_launchers_other_advisories(build, tmp_path):
    """Nothing kept back in the launcher: its point-gap line is still the
    executable's whole advice."""
    text = _low_dipole(-0.5, 0.001, "GN 2 0 0 0 10.0 0.1")
    if build.dialect == "nec2":
        text = _dipole(0.01)
    exe, ref = _pair(
        build,
        ["d.nec", "d.out"],
        tmp_path,
        files={"d.nec": text},
        all_advisories=True,
    )
    (line,) = advisories(ref.stderr)
    assert exe.stderr == b"momwire: advisories for d.nec" + _EOL + line
    if build.dialect != "nec2":
        assert b"ExtendedKernelDefault" in ref.stderr


@pytest.mark.parametrize("ground", ["GN 2 0 0 0 13.0 0.005", "GN 1"])
def test_a_feed_above_a_ground_reads_free_space(build, ground, tmp_path):
    (line,) = _file(build, _low_dipole(0.5, 0.01, ground), tmp_path)
    assert b" 4 w eps0 a" in line
    assert b"buried" not in line and b"base feed" not in line


# --------------------------------------------------------------------------
# When it is shown
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [None, "off", "", "nonsense"])
def test_the_file_form_is_quiet_unless_asked(build, mode, tmp_path):
    exe, ref = _pair(
        build,
        ["d.nec", "d.out"],
        tmp_path,
        mode=mode,
        files={"d.nec": _dipole(0.01)},
    )
    assert exe.stderr == ref.stderr == b""


@pytest.mark.parametrize("mode", ["stderr", "ON", " 1 ", "yes", "True", "all"])
def test_each_word_that_asks(build, mode, tmp_path):
    assert len(_file(build, _dipole(0.01), tmp_path, mode=mode)) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="a name outside the code page")
def test_a_long_deck_path_is_cut_as_the_launcher_cuts_it(build, tmp_path):
    """The divider keeps the end of a path, counted in what stderr spells:
    an accented letter and one that UTF-8 needs three bytes for."""
    name = "é" * 30 + "x" * 60 + "語" * 20 + ".nec"
    exe, ref = _pair(build, [name, "d.out"], tmp_path, files={name: _dipole(0.01)})
    assert exe.stderr == ref.stderr
    assert ref.stderr.startswith(b"momwire: advisories for ...")
    assert len(advisories(ref.stderr)) == 1


def _stream(texts):
    return "".join(texts).encode()


@pytest.mark.parametrize(("mode", "shown"), [("deck", 3), (None, 0)])
def test_the_stream_names_each_structure(build, mode, shown, tmp_path):
    """`- -`: thick, thin, the same thick deck again, another."""
    text = _stream(_dipole(a, close="NX") for a in (0.01, 0.001, 0.01, 0.006))
    exe, ref = _pair(build, ["-", "-"], tmp_path, mode=mode, stdin=text)
    assert exe.stderr == ref.stderr, (exe.stderr, ref.stderr)
    assert len(advisories(ref.stderr)) == shown
    for n in (1, 3, 4) if shown else ():
        assert b"advisories for structure %d of the stream" % n in ref.stderr


def test_the_byte_cap_is_the_launchers(build, tmp_path):
    """One process writes at most 3072 bytes of advisories, then says so
    once."""
    text = _stream(_dipole(0.01 + 1e-4 * k, close="NX") for k in range(5))
    exe, ref = _pair(build, ["-", "-"], tmp_path, stdin=text)
    assert exe.stderr == ref.stderr, (exe.stderr, ref.stderr)
    assert len(advisories(ref.stderr)) < 5
    assert ref.stderr.count(b"further advisories not shown") == 1


@pytest.mark.parametrize(("mode", "shown"), [("deck", 1), ("all", 2)])
def test_a_repeat_within_one_deck(build, mode, shown, tmp_path):
    """Two identical structures of one file."""
    if build.dialect != "nec5":
        pytest.skip("a file holds one structure in this dialect")
    text = _dipole(0.01, close="NX") + _dipole(0.01)
    assert len(_file(build, text, tmp_path, mode=mode)) == shown


# --------------------------------------------------------------------------
# The NEC-2 portal's bare stdin
# --------------------------------------------------------------------------

_LINE = "TL 1 11 2 11 300.0 0.25 0 0 0 0"


def _networked(radius, close="NX"):
    wires = "\n".join(
        f"GW {t} 21 {0.4 * t} 0 -0.25 {0.4 * t} 0 0.25 {radius!r}" for t in (1, 2)
    )
    return _deck(wires, _LINE + "\nEX 0 1 11 0 1.0 0", close=close)


@pytest.mark.parametrize("mode", [None, "off", "deck", "all"])
@pytest.mark.parametrize(
    ("decks", "shown"),
    [
        (lambda: [_dipole(0.01), _dipole(0.001)], 1),
        # each text once a process
        (lambda: [_dipole(a) for a in (0.01, 0.006, 0.01, 0.006)], 2),
        # and again after a network solve, which resets the interpreter's
        # memory of what it has shown
        (lambda: [_dipole(0.01), _networked(0.0005), _dipole(0.01)], 2),
        (lambda: [_networked(0.01), _networked(0.01), _dipole(0.006)], 3),
        (lambda: [_dipole(0.001)], 0),
    ],
    ids=["thick and thin", "repeats", "after a network", "networked", "thin"],
)
def test_bare_stdin_always_shows_each_text_once(build, decks, shown, mode, tmp_path):
    if build.dialect != "nec2":
        pytest.skip("bare stdin is the NEC-2 portal's")
    text = "".join(d.replace("\nEN\n", "\nNX\n") for d in decks()).encode()
    exe, ref = _pair(build, [], tmp_path, mode=mode, stdin=text)
    want = without_location(ref.stderr)
    assert exe.stderr == want, (exe.stderr, ref.stderr)
    assert len(advisories(want)) == shown
