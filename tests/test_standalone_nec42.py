"""momwire-nec42-sinusoidal-standalone (standalone/, MW_EXE_BASIS=sin42,
momwire#1607 B4b): the NEC-4.2 slot's sinusoidal launcher as one Python-free
executable; and the same for momwire-nec42-bs2-standalone (MW_EXE_BASIS=bspline_nec42, momwire#1607 Phase C2), the
slot's default launcher `momwire-nec42` (bs2).

Every printout is held to `momwire-nec42-sinusoidal`'s (this environment's
launcher) byte for byte, except the two lines the NEC-4.2 slot fills with
MEASURED time -- `FILL= ... SEC.,  FACTOR= ... SEC.` and `RUN TIME =` --
which are masked by exact line pattern, the same number on both sides
(`_mask`). Covered:
- every fixture deck, read as a NEC-4.2 deck: what the C++ route serves prints the
  launcher's bytes; what it declines is a refusal printout saying "not
  served by this build" (the list of what this build does not serve yet);
- the launcher layer: the argument errors, `-version`, a refused '-',
  4nec2's stdin form, an unreadable deck, an unwritable printout, no `.GMO`
  ever (the NEC-4.2 slot writes none), and a C++ exception as the INTERNAL
  ERROR printout in the NEC-4.2 frame;
- SimNEC's streaming call, `- -`: NX chains, a refusal and EN mid-stream,
  CRLF, and stdin closing mid-structure.

The executable needs its OpenBLAS and a CMake build, which only the
`standalone` workflow's Linux job makes, so this module runs only when
MOMWIRE_NEC42_SIN_STANDALONE_EXE (or MOMWIRE_NEC42_STANDALONE_EXE) names
one.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from _standalone_version import assert_standalone_line

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
NEC42 = FIXTURES / "eznec_nec42"
# The same gates hold `momwire-nec42-bs2-standalone` (MW_EXE_BASIS=bspline_nec42, momwire#1607 Phase C2)
# to `momwire-nec42`, the slot's default (bs2), under
# MOMWIRE_NEC42_STANDALONE_EXE.
_BS = os.environ.get("MOMWIRE_NEC42_STANDALONE_EXE")
EXE = os.environ.get("MOMWIRE_NEC42_SIN_STANDALONE_EXE") or _BS
if EXE is not None and EXE == _BS:
    BASIS = "bs2"
else:
    BASIS = "sinusoidal"
LAUNCHER = "momwire-nec42" if BASIS == "bs2" else f"momwire-nec42-{BASIS}"

pytestmark = pytest.mark.skipif(
    not EXE,
    reason="neither MOMWIRE_NEC42_SIN_STANDALONE_EXE nor "
    "MOMWIRE_NEC42_STANDALONE_EXE names a built executable",
)

DIPOLE = NEC42 / "0224_dipole-ex0.nec"
CURRENT = NEC42 / "0223_dipole-ex6.nec"
# wires on both sides of the interface with no crossing junction: served by
# the point-matched copy (momwire#1718 S12: the transmitted blocks)
GROUND = NEC42 / "probes" / "p9_above_and_buried_gn2.nec"
REFUSED = NEC42 / "refused" / "r1_gd_after_a_run.nec"
DECKS = (DIPOLE, CURRENT, GROUND, REFUSED)

FILL = re.compile(rb"^( {24}FILL=)[ 0-9.]{9}( SEC\.,  FACTOR=)[ 0-9.]{9}( SEC\.)$")
RUN_TIME = re.compile(rb"^( RUN TIME =)[ 0-9.]{10}$")


def _mask(printout: bytes) -> tuple[bytes, int]:
    out, n = [], 0
    for line in re.split(rb"(\r\n)", printout):
        m = FILL.match(line)
        if m:
            line = m.group(1) + b"<t>" + m.group(2) + b"<t>" + m.group(3)
            n += 1
        else:
            m = RUN_TIME.match(line)
            if m:
                line = m.group(1) + b"<t>"
                n += 1
        out.append(line)
    return b"".join(out), n


def _launcher(name: str = LAUNCHER) -> str:
    found = shutil.which(name) or str(Path(sys.executable).parent / name)
    assert Path(found).exists(), found
    return found


# The launcher's resident server, private to this module's process: one
# started by another environment (another variant, say) is not this one.
_RUNTIME = tempfile.mkdtemp(prefix="mw-nec42-exe-")


def _env(**extra) -> dict:
    # MOMWIRE_BELOW_ANCHORS=off: a buried deck's below grid is the exact one
    # on both sides (its anchors follow the frequencies a process has seen)
    return dict(
        os.environ,
        MOMWIRE_THREADS="1",
        MOMWIRE_PORTAL_RUNTIME_DIR=_RUNTIME,
        MOMWIRE_BELOW_ANCHORS="off",
        **extra,
    )


def _both(argv_tail, tmp_path, *, stdin_text=None, prepare=None, env=None):
    """The executable's and the launcher's run of one command line, each in
    its own copy of the working directory."""
    out = []
    for name, prog in (("exe", EXE), ("launcher", _launcher())):
        d = tmp_path / name
        d.mkdir(parents=True)
        for f in DECKS:
            shutil.copy(f, d / f.name)
        if prepare is not None:
            prepare(d)
        stdin = subprocess.DEVNULL
        if stdin_text is not None:
            (d / "stdin.txt").write_bytes(stdin_text.encode())
            stdin = open(d / "stdin.txt", "rb")  # noqa: SIM115 - closed below
        try:
            out.append(
                subprocess.run(
                    [prog, *argv_tail],
                    cwd=d,
                    stdin=stdin,
                    env=_env(**(env or {})),
                    capture_output=True,
                    check=False,
                )
            )
        finally:
            if stdin_text is not None:
                stdin.close()
    return out[0], out[1], tmp_path / "exe", tmp_path / "launcher"


def _files(d: Path) -> dict[str, tuple[bytes, int]]:
    return {
        p.name: _mask(p.read_bytes())
        for p in sorted(d.iterdir())
        if p.is_file() and p.name != "stdin.txt"
    }


def _same(exe, ref, de, dl):
    assert (exe.returncode, exe.stdout) == (ref.returncode, ref.stdout), (
        exe.stdout,
        ref.stdout,
    )
    assert _files(de) == _files(dl)


def test_no_python_anywhere_in_the_executable():
    ldd = subprocess.run(["ldd", EXE], capture_output=True, text=True, check=True)
    assert "python" not in ldd.stdout.lower(), ldd.stdout
    blob = Path(EXE).read_bytes().lower()
    for word in (b"libpython", b"pyconfig", b"py_initialize", b"site-packages"):
        assert word not in blob, word


def test_the_version_line_marks_the_executable():
    """The launcher's line, NAME suffixed `-standalone-<variant>`
    (momwire#1831). The launcher named is the one of the basis that answers
    (momwire#1782): bs2's line says `momwire-nec42-bs2`, not the slot default's
    bare `momwire-nec42`, because the executable answers other degrees too."""
    named = f"momwire-nec42-{BASIS}"
    exe = subprocess.run([EXE, "-version"], capture_output=True, check=True)
    ref = subprocess.run(
        [_launcher(named), "-version"], capture_output=True, check=True
    )
    assert_standalone_line(exe.stdout, ref.stdout)
    assert exe.stdout.startswith(f"NEC42 {named}-standalone-".encode())


def _decks(root: Path):
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]


def _nec42_decks():
    return _decks(NEC42)


@pytest.mark.parametrize(
    "deck", _decks(FIXTURES), ids=lambda p: str(p.relative_to(FIXTURES))
)
def test_a_fixture_deck_answers_as_the_launcher(deck, tmp_path):
    """Each fixture deck read as a NEC-4.2 deck, the printout file: the
    launcher's bytes under the time mask when the C++ route answers (or the
    slot refuses), else a named refusal. A deck the executable declines is
    skipped BEFORE the launcher runs: a deck this build does not serve is
    never solved by Python here (some are far too large for a test)."""
    exe_out = tmp_path / "exe.out"
    r = subprocess.run([EXE, str(deck), str(exe_out)], env=_env(), capture_output=True)
    assert r.returncode == 0 and r.stdout == b"", r
    exe = exe_out.read_bytes()
    if b"NEC ERROR - not served by this build" in exe:
        why = exe.split(b"not served by this build: ")[1][:80].decode()
        pytest.skip("not served by this build: " + why)
    ref_out = tmp_path / "launcher.out"
    r = subprocess.run(
        [_launcher(), str(deck), str(ref_out)], env=_env(), capture_output=True
    )
    assert r.returncode == 0 and r.stdout == b"", r
    assert _mask(exe) == _mask(ref_out.read_bytes())
    assert not list(tmp_path.glob("*.GMO"))


def test_the_corpus_is_mostly_served(tmp_path):
    """Not vacuous: the free-space NEC-4.2 fixtures are answered by the C++
    route, not refused by name."""
    served = 0
    for deck in _nec42_decks():
        out = tmp_path / "x.out"
        subprocess.run([EXE, str(deck), str(out)], env=_env(), check=True)
        served += b"not served by this build" not in out.read_bytes()
    assert served >= 30, served


@pytest.mark.parametrize(
    "argv",
    [["only-one.nec"], ["a.nec", "b.out", "c"], ["x.nec", "-"]],
    ids=["one argument", "three arguments", "streaming out"],
)
def test_the_command_line_edges(argv, tmp_path):
    exe, ref, de, dl = _both(argv, tmp_path)
    _same(exe, ref, de, dl)
    assert exe.stderr.strip() == ref.stderr.strip()


@pytest.mark.parametrize(
    "stdin_text",
    [
        f"{DIPOLE.name}\nd.out\n",
        f'  "{DIPOLE.name}"  \r\n\t"d.out"\r\n',
        f"{DIPOLE.name}\n",
        "",
        "missing.nec\nm.out\n",
    ],
    ids=["plain", "quoted and padded", "one name", "empty", "missing deck"],
)
def test_the_stdin_form(stdin_text, tmp_path):
    _same(*_both([], tmp_path, stdin_text=stdin_text))


@pytest.mark.parametrize(
    "deck",
    ["missing.nec", "sub/"],
    ids=["missing", "directory"],
)
def test_an_unreadable_deck(deck, tmp_path):
    _same(*_both([deck, "x.out"], tmp_path, prepare=lambda d: (d / "sub").mkdir()))


def test_a_refused_deck_and_an_unserved_one(tmp_path):
    _same(*_both([REFUSED.name, "x.out"], tmp_path))
    run = _both([GROUND.name, "y.out"], tmp_path / "g")
    # the mixed deck is served as the launcher serves it (momwire#1718 S12:
    # the transmitted blocks)
    _same(*run)
    assert b"NEC ERROR" not in (run[2] / "y.out").read_bytes()


def test_an_unwritable_printout(tmp_path):
    _same(*_both([DIPOLE.name, "nodir/x.out"], tmp_path))


@pytest.mark.parametrize(
    "fail, line",
    [
        ("alloc", "INTERNAL ERROR IN MOMWIRE ENGINE - MemoryError: std::bad_alloc"),
        (
            "runtime",
            "INTERNAL ERROR IN MOMWIRE ENGINE - RuntimeError: injected by MW_EXE_FAIL",
        ),
    ],
)
def test_a_cxx_exception_is_the_internal_error_printout(fail, line, tmp_path):
    from momwire.dropin.nec5 import _printout, _shell

    out = tmp_path / "x.out"
    r = subprocess.run(
        [EXE, str(DIPOLE), str(out)], env=_env(MW_EXE_FAIL=fail), capture_output=True
    )
    assert r.returncode == 0
    want = tmp_path / "want.out"
    text = DIPOLE.read_bytes().decode("latin-1")
    _shell.write_printout(
        want, _printout.render_refusal(text, line, basis=BASIS, dialect="nec4")
    )
    got = out.read_bytes()
    assert got.split(b"\r\n")[2:] == want.read_bytes().split(b"\r\n")[2:]
    assert line.encode() in got


def _printouts(stdout: bytes) -> list[bytes]:
    """A stream's stdout cut into its printouts (each opens "1", then the
    engine stamp)."""
    return [x for x in re.split(rb"(?=1\r\n momwire )", stdout) if x]


def _cards(deck: Path) -> bytes:
    data = deck.read_bytes()
    return data[: data.rindex(b"EN")]


_ONE = _cards(DIPOLE) + b"NX\n"
_TWO = _cards(CURRENT) + b"NX\n"
_STREAMS = {
    "empty": b"",
    "two structures, no EN": _ONE + _TWO,
    "EN closes it": _ONE + DIPOLE.read_bytes() + _ONE,
    "a refusal mid-stream": _ONE + _cards(REFUSED) + b"NX\n" + _ONE,
    "an unserved structure": _ONE + _cards(GROUND) + b"NX\n" + _ONE,
    "stdin closes mid-structure": _ONE + _cards(DIPOLE)[:120],
    "CRLF": (_ONE + _TWO).replace(b"\n", b"\r\n"),
}


@pytest.mark.parametrize("stream", list(_STREAMS.values()), ids=list(_STREAMS))
def test_the_streaming_call(stream, tmp_path):
    """SimNEC's `- -` (momwire#1592): the same printouts on stdout (under the
    time mask), exit 0, no file written. A structure this build does not
    serve is its named refusal, which ends the stream as a refusal does."""
    runs = []
    for name, prog in (("exe", EXE), ("launcher", _launcher())):
        d = tmp_path / name
        d.mkdir()
        runs.append(
            subprocess.run(
                [prog, "-", "-"], cwd=d, input=stream, env=_env(), capture_output=True
            )
        )
        assert list(d.iterdir()) == []
    exe, ref = runs
    assert exe.returncode == ref.returncode == 0
    if b"not served by this build" in exe.stdout:
        # the printouts before it are the launcher's; the unserved structure
        # is the named refusal, and the stream ends there
        mine, theirs = _printouts(exe.stdout), _printouts(ref.stdout)
        assert b"not served by this build" in mine[-1]
        assert [_mask(x) for x in mine[:-1]] == [
            _mask(x) for x in theirs[: len(mine) - 1]
        ]
        return
    assert _mask(exe.stdout) == _mask(ref.stdout)
    assert exe.stderr == b""


# --- the Sommerfeld store (the perf-1028 study's finding 3) --------------------

GN2 = NEC42 / "0231_dipole-10m-gn2.nec"
BURIED = NEC42 / "0239_dipole-buried-gn3.nec"


@pytest.mark.parametrize("deck", [GN2, BURIED], ids=["gn2 masters", "buried table"])
def test_the_ground_store_is_kept_and_moves_no_byte(deck, tmp_path):
    """Every NEC-4.2 executable keeps its Sommerfeld masters (GN 2 above the
    plane) and its below/below table (a buried deck) in the store between
    runs, as the NEC-5 ones do: run cold, the store holds the grids; a second
    run reads them (MOMWIRE_TIMES counts no build) and prints the cold run's
    bytes, which are the launcher's under the time mask. Until the sinusoidal
    route configured the store, its warm run refilled every grid."""
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    store = tmp_path / "store"
    env = _env(MOMWIRE_SOMM_CACHE_DIR=str(store), MOMWIRE_SOMM_CACHE="1")
    ref = subprocess.run(
        [_launcher(), str(deck), str(tmp_path / "ref.out")],
        env=env,
        capture_output=True,
        check=False,
    )
    assert ref.returncode == 0, ref.stderr
    want = _mask((tmp_path / "ref.out").read_bytes())

    def exe_run(name):
        r = subprocess.run(
            [EXE, str(deck), str(tmp_path / f"{name}.out")],
            env=dict(env, MOMWIRE_TIMES="1"),
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        assert _mask((tmp_path / f"{name}.out").read_bytes()) == want, name
        (line,) = tc.times_lines(r.stderr)
        return line

    cold = exe_run("cold")
    assert sorted((store / "exe").glob("*/*.grid")), "nothing kept"
    warm = exe_run("warm")
    assert cold["ground_built"] > 0 and warm["ground_built"] == 0, (cold, warm)
    assert warm["ground_disk"] >= 1, warm


# --- momwire#1911: the one fill-reuse switch, MOMWIRE_X_PAIR_REUSE --------------
#
# Every executable accepts it (reach 11): nec42-sinusoidal runs the
# point-matched fill's plan (`_sin_pair_reuse_core.h`), nec42-bs2 bs2's census
# and its same-edge Toeplitz form (momwire#2063), and each is held to the
# launcher with it on.
_REUSE_ENV = "MOMWIRE_X_PAIR_REUSE"


def _reuse_curtain(ground: str) -> str:
    """Ten parallel wires of 41 segments with no junction (410 segments,
    past both small-deck thresholds): every band of rows repeats. In free space
    the wires stand upright: tilted, their pairs repeat too little to repay
    the plan there, and THE COST RULE (momwire#2047) declines it; over a
    ground, where the rule does not judge, they tilt as before."""
    lam = 299.792458 / 28.0
    lines = ["CM pair reuse curtain", "CE"]
    for i in range(10):
        x = 0.1 * lam * i
        tilt = 0.0 if ground == "free" else 0.3 * (i % 3)
        a, b = (x, 0.0, 1.0), (x + tilt, 0.0, 1.0 + 0.5 * lam)
        if i in (1, 4, 7):
            a, b = b, a
        lines.append(
            f"GW {i + 1} 41 {a[0]:.6f} {a[1]:.6f} {a[2]:.6f} "
            f"{b[0]:.6f} {b[1]:.6f} {b[2]:.6f} 0.002"
        )
    lines += ["GE 0"] if ground == "free" else ["GE 1", "GN 2 0 0 0 13 .005"]
    lines += ["FR 0 3 0 0 28 0.1", "EX 0 6 21 0 1 0", "XQ", "EN"]
    return "\n".join(lines) + "\n"


# The detached transmitted_mixed decks on which nec42-bs2 keys its buried
# cross family under pair_reuse: since momwire#2354 a detached deck takes the
# crossing serve, whose cross family the reuse keys (momwire#2237 step 6).
# Keyed against unkeyed, Python's Y moved at most 1.4e-14 (m6_close) on
# these, under the feature's registered drift of 2e-9 (measured 2026-12-13).
_KEYED_BS2 = {
    "m10_pattern_only.nec",
    "m2_dipole_over_buried.nec",
    "m4_loaded.nec",
    "m6_close.nec",
    "m7_gn3.nec",
    "m9_loaded_nec4.nec",
}


def _reuse_decks():
    return [
        *sorted((FIXTURES / "transmitted_mixed").glob("*.nec")),
        *sorted((FIXTURES / "nec_portal").glob("*.deck")),
        "curtain:free",
        "curtain:somm",
    ]


@pytest.mark.parametrize(
    "deck", _reuse_decks(), ids=lambda p: p if isinstance(p, str) else p.name
)
def test_pair_reuse_answers_as_the_launcher(deck, tmp_path):
    """With the feature on both sides: the launcher's bytes under the time
    mask, line 2 naming +pair_reuse on both. The curtains serve the reuse (a
    plan built that did not decline; on nec42-sinusoidal MW_EXE_TIMES's
    last-fill line says so too); the fixtures, all below the small-deck
    thresholds or mixed, decline it, as Python's route does (on nec42-bs2
    the same-edge Toeplitz form still runs on their long edges, and a
    detached one keys its buried cross family, every other byte the
    unkeyed run's)."""
    if isinstance(deck, str):
        path = tmp_path / f"{deck.replace(':', '_')}.nec"
        path.write_text(_reuse_curtain(deck.split(":")[1]), encoding="latin-1")
    else:
        path = deck
    from momwire import _features

    env = {k: v for k, v in _env().items() if not k.startswith(_features.ENV_PREFIX)}
    env[_REUSE_ENV] = "1"
    exe_out = tmp_path / "exe.out"
    r = subprocess.run(
        [EXE, str(path), str(exe_out)],
        env=dict(env, MW_EXE_TIMES="1"),
        capture_output=True,
    )
    assert r.returncode == 0 and r.stdout == b"", r
    exe = exe_out.read_bytes()
    if b"NEC ERROR - not served by this build" in exe:
        pytest.skip("not served by this build")
    ref_out = tmp_path / "launcher.out"
    r2 = subprocess.run(
        [_launcher(), str(path), str(ref_out)], env=env, capture_output=True
    )
    assert r2.returncode == 0 and r2.stdout == b"", r2
    assert _mask(exe) == _mask(ref_out.read_bytes())
    assert b"+pair_reuse" in exe.split(b"\n")[1]
    # line 3 says whether it was used (momwire#2186): every curtain's three
    # frequencies served, a fixture declined with its reason (on nec42-bs2 a
    # detached one keys its buried cross family, `_KEYED_BS2`), or, refused
    # before any solve, nothing
    note = exe.split(b"\n")[2]
    keyed = BASIS == "bs2" and not isinstance(deck, str) and deck.name in _KEYED_BS2
    if isinstance(deck, str):
        assert note == b" momwire: pair_reuse used at all 3 solves\r", note
    elif keyed:
        assert note == b" momwire: pair_reuse used (buried cross family keyed)\r", note
    elif b"NEC ERROR" not in exe:
        assert note.startswith(b" momwire: pair_reuse not used"), note
    if keyed:
        # the keyed family against the unkeyed serve, in the executable: every
        # byte but lines 2 and 3
        off_out = tmp_path / "off.out"
        off_env = {k: v for k, v in env.items() if k != _REUSE_ENV}
        r3 = subprocess.run(
            [EXE, str(path), str(off_out)], env=off_env, capture_output=True
        )
        assert r3.returncode == 0, r3
        on_lines = _mask(exe)[0].split(b"\n")
        off_lines = _mask(off_out.read_bytes())[0].split(b"\n")
        assert on_lines[:1] + on_lines[3:] == off_lines[:1] + off_lines[3:]
    if isinstance(deck, str):
        if BASIS == "sinusoidal":
            assert b"cxx: reuse last fill served" in r.stderr, r.stderr
        m = re.search(
            rb"cxx: reuse plans built (\d+), declined (\d+), found (\d+)", r.stderr
        )
        assert m and int(m[1]) - int(m[2]) >= 1, r.stderr
        # On against off in the executable itself: every byte but line 2
        # (the reuse moves Zin ~1e-10 at most, under a printed digit).
        off_out = tmp_path / "off.out"
        off_env = {k: v for k, v in env.items() if k != _REUSE_ENV}
        r3 = subprocess.run(
            [EXE, str(path), str(off_out)], env=off_env, capture_output=True
        )
        assert r3.returncode == 0, r3
        on_lines = _mask(exe)[0].split(b"\n")
        off_lines = _mask(off_out.read_bytes())[0].split(b"\n")
        assert on_lines[:1] + on_lines[3:] == off_lines[:1] + off_lines[3:]
        assert on_lines[1] != off_lines[1]
        assert off_lines[2] == b"\r", off_lines[2]


# --- per-deck pragmas: `CM momwire: <name>` (`_features.deck_pragmas`) --------
#
# The card reads as the variable set on for its deck alone, the way the
# variable goes on each executable (`DeckPragmas`): nec42-sinusoidal runs its
# plan, nec42-bs2 withholds it, and the variable at "0" beats the card.
# Rotational symmetry is the drop-ins' alone: its card is ignored here, never
# refused, and named on line 2.
_PRAGMA = "CM momwire: pair_reuse\n"


def _no_feature_env(**extra) -> dict:
    from momwire import _features

    env = {k: v for k, v in _env().items() if not k.startswith(_features.ENV_PREFIX)}
    return dict(env, **extra)


def _reuse_totals(stderr: bytes) -> tuple[int, int]:
    m = re.search(rb"cxx: reuse plans built (\d+), declined (\d+), found (\d+)", stderr)
    assert m, stderr
    return int(m[1]) - int(m[2]), int(m[3])


@pytest.mark.parametrize("ground", ["free", "somm"])
def test_the_pair_reuse_pragma_goes_the_variables_way(ground, tmp_path):
    """The card alone, on nec42-sinusoidal and nec42-bs2 (which runs bs2's
    reuse, momwire#2063): the launcher's bytes under the time mask, line 2
    naming +pair_reuse, the plan served. The card's printout is the
    variable's, and "0" beats it."""
    deck = tmp_path / "pragma.nec"
    deck.write_text(_PRAGMA + _reuse_curtain(ground), encoding="latin-1")
    outs, ran = {}, {}
    for state in (None, "1", "0"):
        env = _no_feature_env(MW_EXE_TIMES="1")
        if state is not None:
            env[_REUSE_ENV] = state
        out = tmp_path / f"{state}.out"
        r = subprocess.run([EXE, str(deck), str(out)], env=env, capture_output=True)
        assert r.returncode == 0 and r.stdout == b"", r
        outs[state] = _mask(out.read_bytes())
        ran[state] = _reuse_totals(r.stderr)[0] >= 1
    assert b"NEC ERROR" not in outs[None][0]
    assert outs[None] == outs["1"]
    assert not ran["0"]
    assert b"+" not in outs["0"][0].split(b"\n")[1]
    assert ran[None]
    assert b"+pair_reuse" in outs[None][0].split(b"\n")[1]
    ref_out = tmp_path / "launcher.out"
    r2 = subprocess.run(
        [_launcher(), str(deck), str(ref_out)],
        env=_no_feature_env(),
        capture_output=True,
    )
    assert r2.returncode == 0 and r2.stdout == b"", r2
    assert _mask(ref_out.read_bytes()) == outs[None]


def test_a_rotational_symmetry_pragma_is_ignored_not_refused(tmp_path):
    """No executable carries rotational symmetry: its card is ignored, exit 0
    with a printout whose line 2 says so, every other byte the deck's with
    the card spelled as prose."""
    body = DIPOLE.read_text(encoding="latin-1")
    outs = {}
    for key, head in (
        ("card", "CM momwire: rotational_symmetry\n"),
        ("prose", "CM momwire- rotational_symmetry\n"),
    ):
        deck = tmp_path / f"{key}.nec"
        deck.write_text(head + body, encoding="latin-1", newline="")
        out = tmp_path / f"{key}.out"
        r = subprocess.run(
            [EXE, str(deck), str(out)], env=_no_feature_env(), capture_output=True
        )
        assert r.returncode == 0 and r.stdout == b"" and r.stderr == b"", r
        outs[key] = _mask(out.read_bytes())[0].split(b"\n")
    card, prose = outs["card"], outs["prose"]
    note = b" (pragma ignored: rotational_symmetry)"
    assert card[1].rstrip(b"\r") == prose[1].rstrip(b"\r") + note
    assert [x.replace(b"momwire:", b"momwire-") for x in card[2:]] == prose[2:]


# --- momwire#1898: kcl_nullspace (reach 9, on by default since 2026-11-28) -------
#
# nec42-bs2's port solve eliminates the junction rows before the factor unless
# MOMWIRE_X_KCL_NULLSPACE is set off; nec42-sinusoidal (level 10) is past its
# reach and has no bs2 solve, so there the variable on is refused and off is
# accepted. MW_EXE_TIMES's kcl line counts the routes the port solves took.
_KCL = "MOMWIRE_X_KCL_NULLSPACE"


def _kcl_routes(stderr: bytes) -> tuple[int, int]:
    m = re.search(rb"cxx: kcl routes reduced (\d+), schur (\d+)", stderr)
    assert m, stderr
    return int(m[1]), int(m[2])


@pytest.mark.reach(9)
@pytest.mark.parametrize("state", [None, "0", "1"], ids=["default", "off", "on"])
def test_kcl_nullspace_answers_as_the_launcher(state, tmp_path):
    """At its default, set off and set on, a deck with junction rows of three
    and two entries: on nec42-bs2 the launcher's bytes under the time mask,
    line 2 never naming it (default-on), the reduction run exactly when it is
    not set off (one reduced solve, no Schur fallback), and the printout the
    same bytes with it off; on nec42-sinusoidal "1" is refused by name."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_kcl_nullspace_cxx_1898 import THREE_WIRE_NODE

    from momwire import _features

    path = tmp_path / "kcl.nec"
    path.write_text(THREE_WIRE_NODE, encoding="latin-1")
    env = _no_feature_env()
    if state is not None:
        env[_KCL] = state
    exe_out = tmp_path / "exe.out"
    r = subprocess.run(
        [EXE, str(path), str(exe_out)],
        env=dict(env, MW_EXE_TIMES="1"),
        capture_output=True,
    )
    if BASIS != "bs2" and state == "1":
        assert r.returncode == 2, r
        # MW_EXE_TIMES's own `cxx:` lines are not the refusal: a fat program
        # names its pick before anything else runs (momwire#2228)
        err = b"".join(
            line
            for line in r.stderr.splitlines(keepends=True)
            if not line.startswith(b"cxx: ")
        )
        assert (
            err == (_features.EXE_REFUSAL.format(name="kcl_nullspace") + "\n").encode()
        )
        return
    assert r.returncode == 0 and r.stdout == b"", r
    exe = exe_out.read_bytes()
    ref_out = tmp_path / "launcher.out"
    r2 = subprocess.run(
        [_launcher(), str(path), str(ref_out)], env=env, capture_output=True
    )
    assert r2.returncode == 0 and r2.stdout == b"", r2
    assert _mask(exe) == _mask(ref_out.read_bytes())
    assert b"kcl_nullspace" not in exe.split(b"\n")[1]
    runs = BASIS == "bs2" and state != "0"
    assert _kcl_routes(r.stderr) == ((1, 0) if runs else (0, 0)), r.stderr
    if state is None:
        # against the Schur route in the executable itself: every byte
        off_out = tmp_path / "off.out"
        r3 = subprocess.run(
            [EXE, str(path), str(off_out)],
            env=dict(env, **{_KCL: "0"}),
            capture_output=True,
        )
        assert r3.returncode == 0, r3
        assert _mask(exe)[0] == _mask(off_out.read_bytes())[0]


# --- momwire#2407: feed_break (reach 9 since 2026-12-21, off by default) --------
#
# nec42-bs2 runs MOMWIRE_X_FEED_BREAK=1 as its launcher does (EXE_FEATURES):
# every point feed and lumped load at a segment centre is solved on two
# halves with a C0 knot between them, so the printout moves (toward the
# converged answer) and is the launcher's bytes under the time mask, line 2
# naming `+feed_break` and never "uncertified". nec42-sinusoidal (level 10,
# past its reach, and no bs2 basis) refuses it on by name. The decks are the
# invented ones of tests/data/feed_break_2407.
_FEED_BREAK = "MOMWIRE_X_FEED_BREAK"
_FEED_BREAK_DECKS = sorted((ROOT / "tests" / "data" / "feed_break_2407").glob("*.nec"))


@pytest.mark.reach(9)
@pytest.mark.parametrize("deck", _FEED_BREAK_DECKS, ids=lambda p: p.stem)
def test_feed_break_answers_as_the_launcher(deck, tmp_path):
    from momwire import _features

    env = _no_feature_env(**{_FEED_BREAK: "1"})
    exe_out = tmp_path / "exe.out"
    r = subprocess.run([EXE, str(deck), str(exe_out)], env=env, capture_output=True)
    if BASIS != "bs2":
        assert r.returncode == 2, r
        assert (
            r.stderr
            == (_features.EXE_REFUSAL.format(name="feed_break") + "\n").encode()
        ), r.stderr
        assert not exe_out.exists()
        return
    assert r.returncode == 0 and r.stdout == b"", r
    exe = exe_out.read_bytes()
    ref_out = tmp_path / "launcher.out"
    r2 = subprocess.run(
        [_launcher(), str(deck), str(ref_out)], env=env, capture_output=True
    )
    assert r2.returncode == 0 and r2.stdout == b"", r2
    assert _mask(exe) == _mask(ref_out.read_bytes())
    line2 = exe.split(b"\n")[1].rstrip(b"\r")
    assert line2.endswith(b" +feed_break"), line2
    # the break ran: off, the executable prints another answer
    off_out = tmp_path / "off.out"
    r3 = subprocess.run(
        [EXE, str(deck), str(off_out)],
        env=_no_feature_env(**{_FEED_BREAK: "0"}),
        capture_output=True,
    )
    assert r3.returncode == 0, r3
    on_body = _mask(exe)[0].split(b"\n")[2:]
    off_body = _mask(off_out.read_bytes())[0].split(b"\n")[2:]
    assert on_body != off_body


# The guard where the exact kernel runs, and line 2 where the break acts
# (momwire#2407, 12-23; tests/test_feed_break_guard_kernel_2407.py holds the
# in-process hook to the Python slot on the same invented decks): 61
# segments, 5 mm, the 1.64-radii halves engage "auto", so the break is kept
# and line 2 names it; 29 segments, the 3.45-radii halves do not, so the
# guard declines and the printout is the off one byte for byte, line 2
# included.
_GUARD_DECKS = {
    "kept61": (
        "CM momwire#2407 invented 61-segment 5 mm dipole\nCE\n"
        "GW 1,61,0.,-.5,10.,0.,.5,10.,.005\nGE 0\nFR 0,1,0,0,140.\n"
        "EX 0,1,31,0,1.,0.\nXQ 0\nEN\n"
    ),
    "declined29": (
        "CM momwire#2407 invented 29-segment 5 mm dipole\nCE\n"
        "GW 1,29,0.,-.5,10.,0.,.5,10.,.005\nGE 0\nFR 0,1,0,0,140.\n"
        "EX 0,1,15,0,1.,0.\nXQ 0\nEN\n"
    ),
}


@pytest.mark.reach(9)
@pytest.mark.parametrize("name", sorted(_GUARD_DECKS))
def test_feed_break_guard_and_line_2_as_the_launcher(name, tmp_path):
    if BASIS != "bs2":
        pytest.skip("nec42-bs2's route")
    deck = tmp_path / f"{name}.nec"
    deck.write_text(_GUARD_DECKS[name], encoding="latin-1")
    outs = {}
    for who, prog, state in (
        ("exe", EXE, "1"),
        ("launcher", _launcher(), "1"),
        ("off", EXE, "0"),
    ):
        out = tmp_path / f"{who}.out"
        r = subprocess.run(
            [prog, str(deck), str(out)],
            env=_no_feature_env(**{_FEED_BREAK: state}),
            capture_output=True,
        )
        assert r.returncode == 0 and r.stdout == b"", r
        outs[who] = out.read_bytes()
    assert _mask(outs["exe"]) == _mask(outs["launcher"])
    line2 = outs["exe"].split(b"\n")[1].rstrip(b"\r")
    if name == "kept61":
        assert line2.endswith(b" +feed_break"), line2
        assert (
            _mask(outs["exe"])[0].split(b"\n")[2:]
            != (_mask(outs["off"])[0].split(b"\n")[2:])
        )
    else:
        assert b"feed_break" not in line2, line2
        assert _mask(outs["exe"]) == _mask(outs["off"])


# --- momwire#2494 / #2497: bend_exact_kernel (reach 9 since 2026-12-26, on by
# default since 2026-12-27) ----------------------------------------------------
#
# nec42-bs2 runs it with MOMWIRE_X_BEND_EXACT_KERNEL unset, as its launcher
# does, and under "1" (EXE_FEATURES): bs2's solve adds the exact ring kernel
# on the near non-coaxial pairs (`_bend_bs2_core.h`), so the printout is the
# launcher's bytes under the time mask, line 2 naming neither the feature
# nor "uncertified", and the answer moves against "0" on every deck but the
# buried ones, where bs2 steps aside (as Python does). nec42-sinusoidal
# (level 10, past its reach; the sinusoidal family does not honour it)
# refuses it on by name. The decks are the invented ones of
# tests/data/bend_exact_kernel_exe_2494 and
# tests/data/razor_bend_exact_kernel_exe_2494.
_BEND = "MOMWIRE_X_BEND_EXACT_KERNEL"
_BEND_DECKS = sorted(
    p
    for d in ("bend_exact_kernel_exe_2494", "razor_bend_exact_kernel_exe_2494")
    for p in (ROOT / "tests" / "data" / d).glob("*.nec")
)


def _has_buried_wire(deck: Path) -> bool:
    """A GW card with an end below z = 0 (these decks' ground plane)."""
    for line in deck.read_text(encoding="latin-1").splitlines():
        f = [x for x in re.split(r"[,\s]+", line.strip()) if x]
        if f and f[0] == "GW" and len(f) >= 9:
            if float(f[5]) < 0.0 or float(f[8]) < 0.0:
                return True
    return False


@pytest.mark.reach(9)
@pytest.mark.parametrize(
    "deck", _BEND_DECKS, ids=lambda p: f"{p.parent.name.split('_')[0]}-{p.stem}"
)
def test_bend_exact_kernel_answers_as_the_launcher(deck, tmp_path):
    from momwire import _features

    env = _no_feature_env(**{_BEND: "1"})
    exe_out = tmp_path / "exe.out"
    r = subprocess.run([EXE, str(deck), str(exe_out)], env=env, capture_output=True)
    if BASIS != "bs2":
        assert r.returncode == 2, r
        assert (
            r.stderr
            == (_features.EXE_REFUSAL.format(name="bend_exact_kernel") + "\n").encode()
        ), r.stderr
        assert not exe_out.exists()
        return
    assert r.returncode == 0 and r.stdout == b"", r
    exe = exe_out.read_bytes()
    ref_out = tmp_path / "launcher.out"
    r2 = subprocess.run(
        [_launcher(), str(deck), str(ref_out)], env=env, capture_output=True
    )
    assert r2.returncode == 0 and r2.stdout == b"", r2
    assert _mask(exe) == _mask(ref_out.read_bytes())
    line2 = exe.split(b"\n")[1].rstrip(b"\r")
    assert b"uncertified" not in line2, line2
    assert b"bend_exact_kernel" not in line2, line2
    # unset is "1": on by default (2026-12-27), on the launcher too
    dflt_out, dflt_ref = tmp_path / "default.out", tmp_path / "default_ref.out"
    env0 = _no_feature_env()
    r4 = subprocess.run([EXE, str(deck), str(dflt_out)], env=env0, capture_output=True)
    assert r4.returncode == 0 and r4.stdout == b"", r4
    r5 = subprocess.run(
        [_launcher(), str(deck), str(dflt_ref)], env=env0, capture_output=True
    )
    assert r5.returncode == 0 and r5.stdout == b"", r5
    assert _mask(dflt_out.read_bytes()) == _mask(exe)
    assert _mask(dflt_ref.read_bytes()) == _mask(exe)
    # the correction ran wherever Python's does: off, another answer
    off_out = tmp_path / "off.out"
    r3 = subprocess.run(
        [EXE, str(deck), str(off_out)],
        env=_no_feature_env(**{_BEND: "0"}),
        capture_output=True,
    )
    assert r3.returncode == 0, r3
    on_body = _mask(exe)[0].split(b"\n")[2:]
    off_body = _mask(off_out.read_bytes())[0].split(b"\n")[2:]
    # bs2 steps aside on every buried deck, Python's route as well
    if _has_buried_wire(deck):
        assert on_body == off_body
    else:
        assert on_body != off_body


# --- momwire#1173 / #2513: crossing_cheb (on by default since 2026-12-09, reach 9
# since 2026-12-27) ---------------------------------------------------------------
#
# nec42-bs2 runs bs2's crossing table (`bspline_crossing_cheb`, the C++ serve
# the Python NEC-4.2 drop-in hands its matrix to) by default and under "1",
# as its launcher does: the launcher's bytes under the time mask, line 2 never
# naming it (default-on) and never "uncertified", the table built
# (MW_EXE_TIMES) exactly when it is not set off on a deck over the size
# scope. The table moves Zin by about 1e-9, under the printout's five
# figures, so the bytes alone cannot tell table from shipped serve: the
# `crossing_cheb fills` line is what proves the route ran. rod2r is under the
# scope, so it takes the shipped serve whatever is asked. nec42-sinusoidal
# (level 10, past its reach, no bs2 crossing serve) refuses "1" by name and
# answers unset as with "0". The decks are the invented ones of
# tests/data/crossing_cheb_1173.
_CHEB = "MOMWIRE_X_CROSSING_CHEB"
_CHEB_DECKS = ROOT / "tests" / "data" / "crossing_cheb_1173"
# over the scope: hub8 on both counts, hub8_one on one radius, rod2r_field on
# its node pairs alone, hub3 on its plane pairs alone; rod2r under both
_CHEB_OVER = ("hub8", "hub8_one", "rod2r_field", "hub3")
_CHEB_UNDER = ("rod2r",)


def _cheb_counts(stderr: bytes) -> tuple[int, int, int]:
    m = re.search(
        rb"cxx: crossing_cheb fills (\d+), declined (\d+), table rows \d+, "
        rb"twin rows \d+, small (\d+)",
        stderr,
    )
    assert m, stderr
    return int(m[1]), int(m[2]), int(m[3])


@pytest.mark.reach(9)
@pytest.mark.parametrize("state", [None, "1", "0"], ids=["default", "on", "off"])
@pytest.mark.parametrize("name", _CHEB_OVER + _CHEB_UNDER)
def test_crossing_cheb_answers_as_the_launcher(name, state, tmp_path):
    from momwire import _features

    deck = _CHEB_DECKS / f"{name}.nec"
    env = _no_feature_env()
    if state is not None:
        env[_CHEB] = state
    exe_out = tmp_path / "exe.out"
    r = subprocess.run(
        [EXE, str(deck), str(exe_out)],
        env=dict(env, MW_EXE_TIMES="1"),
        capture_output=True,
    )
    if BASIS != "bs2" and state == "1":
        assert r.returncode == 2, r
        err = b"".join(
            line
            for line in r.stderr.splitlines(keepends=True)
            if not line.startswith(b"cxx: ")
        )
        assert (
            err == (_features.EXE_REFUSAL.format(name="crossing_cheb") + "\n").encode()
        )
        assert not exe_out.exists()
        return
    assert r.returncode == 0 and r.stdout == b"", r
    exe = exe_out.read_bytes()
    line2 = exe.split(b"\n")[1].rstrip(b"\r")
    assert b"crossing_cheb" not in line2 and b"uncertified" not in line2, line2
    if BASIS != "bs2":
        # unset, past its reach: the printout set off, byte for byte
        if state is None:
            off_out = tmp_path / "off.out"
            r3 = subprocess.run(
                [EXE, str(deck), str(off_out)],
                env=dict(env, **{_CHEB: "0"}),
                capture_output=True,
            )
            assert r3.returncode == 0, r3
            assert _mask(exe) == _mask(off_out.read_bytes())
        return
    ref_out = tmp_path / "launcher.out"
    r2 = subprocess.run(
        [_launcher(), str(deck), str(ref_out)], env=env, capture_output=True
    )
    assert r2.returncode == 0 and r2.stdout == b"", r2
    assert _mask(exe) == _mask(ref_out.read_bytes())
    # the table ran exactly where the launcher's does
    if state == "0":
        assert _cheb_counts(r.stderr) == (0, 0, 0), r.stderr
    elif name in _CHEB_UNDER:
        assert _cheb_counts(r.stderr) == (0, 0, 1), r.stderr
    else:
        assert _cheb_counts(r.stderr) == (1, 0, 0), r.stderr


# --- the transmitted grid's store (momwire#1752 T1) ----------------------------
# Moved from test_standalone_nopython.py at momwire#2354, when bs2's detached
# decks left the transmitted grid for the crossing serve: the sinusoidal
# fill still reads it, so its executable keeps the store's gates.

MIXED = FIXTURES / "transmitted_mixed" / "m3_two_radii.nec"
MIXED_MORE = FIXTURES / "transmitted_store" / "m3_plus_short_vertical.nec"
_GRID_READER = pytest.mark.skipif(
    BASIS != "sinusoidal",
    reason="the transmitted grid's reader is the sinusoidal fill (bs2's "
    "detached decks take the crossing serve since momwire#2354)",
)


def _store_run(prog, deck, out, env):
    r = subprocess.run([prog, str(deck), str(out)], env=env, capture_output=True)
    assert r.returncode == 0, r
    return r


@_GRID_READER
def test_the_transmitted_grid_is_stored_and_moves_no_byte(tmp_path):
    """A mixed deck (wires above and below, no crossing node) fills the
    below->above grid; the executable keeps it in its Sommerfeld store as
    Python keeps it in `_somm_disk_cache`. Run cold, the store holds one
    `trans-*.grid`; a second run reads it (MOMWIRE_TIMES counts no build) and
    leaves it as it was; a damaged file is a miss, refilled to the same bytes;
    every printout is the launcher's."""
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    store = tmp_path / "store"
    env = _env(MOMWIRE_SOMM_CACHE_DIR=str(store), MOMWIRE_SOMM_CACHE="1")
    _store_run(_launcher(), MIXED, tmp_path / "ref.out", env)
    want = _mask((tmp_path / "ref.out").read_bytes())

    def exe_run(name):
        out = tmp_path / f"{name}.out"
        r = _store_run(EXE, MIXED, out, dict(env, MOMWIRE_TIMES="1"))
        assert _mask(out.read_bytes()) == want, name
        (line,) = tc.times_lines(r.stderr)
        return line

    cold = exe_run("cold")
    (grid,) = sorted((store / "exe").glob("*/trans-*.grid"))
    stamp = grid.read_bytes()
    warm = exe_run("warm")
    assert cold["ground_built"] > 0 and warm["ground_built"] == 0, (cold, warm)
    assert warm["ground_disk"] >= 1, warm
    names = sorted(p.name for p in (store / "exe").glob("*/*.grid"))
    assert names and all(len(n) <= 32 for n in names), names
    assert grid.read_bytes() == stamp
    grid.write_bytes(stamp[:-9] + b"\0" * 9)
    exe_run("damaged")
    assert grid.read_bytes() == stamp


@_GRID_READER
def test_the_transmitted_grid_fills_only_what_its_reads_add(tmp_path):
    """The executable fills the below->above grid node by node, only where
    the deck's pairs read it. A second deck on the same grid key (the same
    buried wire, a second vertical) reads more of the lattice: it fills what
    it adds and writes the union back (still one `trans-*.grid`), and the
    first deck run again builds nothing. Every printout is the launcher's."""
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    store = tmp_path / "store"
    env = _env(MOMWIRE_SOMM_CACHE_DIR=str(store), MOMWIRE_SOMM_CACHE="1")
    want = {}
    for deck in (MIXED, MIXED_MORE):
        ref = tmp_path / f"{deck.stem}.ref"
        _store_run(
            _launcher(),
            deck,
            ref,
            dict(env, MOMWIRE_SOMM_CACHE_DIR=str(tmp_path / "ref-store")),
        )
        want[deck] = _mask(ref.read_bytes())

    def exe_run(deck, name):
        out = tmp_path / f"{name}.out"
        r = _store_run(EXE, deck, out, dict(env, MOMWIRE_TIMES="1"))
        assert _mask(out.read_bytes()) == want[deck], name
        (line,) = tc.times_lines(r.stderr)
        return line

    exe_run(MIXED, "first")
    (grid,) = sorted((store / "exe").glob("*/trans-*.grid"))
    first = grid.read_bytes()
    more = exe_run(MIXED_MORE, "more")
    assert more["ground_built"] > 0, more
    assert sorted((store / "exe").glob("*/trans-*.grid")) == [grid]
    assert len(grid.read_bytes()) > len(first) and grid.read_bytes() != first
    again = exe_run(MIXED, "again")
    assert again["ground_built"] == 0 and again["ground_disk"] >= 1, again
