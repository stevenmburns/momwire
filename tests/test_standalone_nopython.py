"""momwire-nec5-razor2p-standalone (standalone/, MW_EXE_NO_PYTHON, momwire#1512):
the launcher layer with no Python in the process.

The corpus gate (`scripts/core_split/exe_compare.py --standalone`) holds every
deck's printout to `momwire-nec5-razor2p`'s. These tests hold the launcher
layer the executable now answers itself -- `momwire_eznec_client`'s argv
rules and `_shell`'s frame -- to the launcher's own bytes: the argument
errors, `-version`, SimNEC's streaming call, 4nec2's stdin form, an
unreadable deck, an unwritable printout or `.GMO`, a deck that refuses or
raises, and what the build does with a deck its C++ route declines (a named
refusal) or a C++ exception (the INTERNAL ERROR printout).

The executable needs its OpenBLAS and a CMake build, which only the
`standalone` workflow's Linux and Windows jobs make, so this module runs only
when MOMWIRE_RAZOR2P_STANDALONE_EXE names one. The launcher it is compared
with is this environment's. On Windows (momwire#1558) the build is MSVC's,
with SciPy's OpenBLAS DLL beside it, held to the same bytes: the launcher
layer is text, and these decks print the same digits on both sides.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from _standalone_version import assert_standalone_line

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SPLIT = ROOT / "scripts" / "core_split"
EXE = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
# Which formulation the executable is (momwire#1517 Phase A): razor2p (the
# default), or bspline for `momwire-nec5-bs2-standalone`, compared with
# `momwire-nec5-bs2`.
BASIS = os.environ.get("MOMWIRE_STANDALONE_BASIS", "razor2p")

pytestmark = pytest.mark.skipif(
    not EXE,
    reason="MOMWIRE_RAZOR2P_STANDALONE_EXE does not name a built executable",
)

DIPOLE = FIXTURES / "razor_printout_3a" / "node_gap_two_sources.nec"
REFUSES = FIXTURES / "razor_printout_3a" / "chain_then_refusal.nec"
RAISES = FIXTURES / "razor_printout_3a" / "echo_raises_nxq.nec"
BURIED = FIXTURES / "razor_printout_somm" / "gn0_buried_radial.nec"
EXAMPLE3 = FIXTURES / "4nec2_example3" / "EXAMPLE3.inp"
DECKS = (DIPOLE, REFUSES, RAISES, BURIED, EXAMPLE3)
# What a build does not serve yet, by deck name (none today).
_NOT_YET: dict[str, str] = {}


def _skip_unserved(*decks):
    for d in decks:
        if Path(d).name in _NOT_YET:
            pytest.skip(f"not served by this build yet: {_NOT_YET[Path(d).name]}")


def _launcher() -> str:
    name = f"momwire-nec5-{BASIS}"
    found = shutil.which(name) or str(Path(sys.executable).parent / name)
    assert Path(found).exists(), found
    return found


def _both(argv_tail, tmp_path, *, stdin_text=None, prepare=None, env=None):
    """The executable's and the launcher's run of one command line, each in
    its own copy of the working directory: (exe, launcher, exe dir, launcher
    dir). `prepare(d)` shapes each directory first."""
    out = []
    for name, prog in (("exe", EXE), ("launcher", _launcher())):
        d = tmp_path / name
        d.mkdir()
        for f in DECKS:
            shutil.copy(f, d / f.name)
        (d / "EXAMPLE3_EN.nec").write_bytes(EXAMPLE3.read_bytes() + b"EN\n")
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
                    env=dict(os.environ, **(env or {})),
                    capture_output=True,
                    check=False,
                )
            )
        finally:
            if stdin_text is not None:
                stdin.close()
    return out[0], out[1], tmp_path / "exe", tmp_path / "launcher"


def _files(d: Path) -> dict[str, bytes]:
    return {
        p.name: p.read_bytes()
        for p in sorted(d.iterdir())
        if p.is_file() and p.name != "stdin.txt"
    }


def _same(exe, ref, de, dl):
    assert (exe.returncode, exe.stdout) == (ref.returncode, ref.stdout), (
        exe.stdout,
        ref.stdout,
    )
    assert _files(de) == _files(dl)


# The platform rule the fixture-deck gates apply (standalone.yml's
# `exe_compare.py --standalone [--rtol win32|macos]`, momwire#1558 and #1559):
# byte for byte on Linux; on Windows (MSVC /fp:fast) and macOS a printout
# that is not the launcher's bytes may still pass within PRINTOUT_RTOL_WIN32
# or PRINTOUT_RTOL_MACOS by `printout_tolerance.ratio`. Both bars are read out
# of exe_compare.py's source, not imported (importing it pins this process's
# CPU environment and loads numpy), so this gate and that one cannot part.
_PLATFORM_RTOL = {"win32": "PRINTOUT_RTOL_WIN32", "darwin": "PRINTOUT_RTOL_MACOS"}


def _printout_rtol() -> float | None:
    """This platform's bar, or None where the rule is byte for byte."""
    name = _PLATFORM_RTOL.get(sys.platform)
    if name is None:
        return None
    for node in ast.parse((SPLIT / "exe_compare.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return float(ast.literal_eval(node.value))
    raise AssertionError(f"exe_compare.py no longer defines {name}")


def _printout_tolerance():
    spec = importlib.util.spec_from_file_location(
        "core_split_printout_tolerance", SPLIT / "printout_tolerance.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _same_by_platform(exe, ref, de, dl):
    """`_same` under the fixture gates' platform rule: the exit status, the
    standard output and the file names exactly; each file the launcher's
    bytes on Linux, and elsewhere its bytes or within this platform's bar."""
    rtol = _printout_rtol()
    if rtol is None:
        _same(exe, ref, de, dl)
        return
    assert (exe.returncode, exe.stdout) == (ref.returncode, ref.stdout), (
        exe.stdout,
        ref.stdout,
    )
    got, want = _files(de), _files(dl)
    assert sorted(got) == sorted(want), (sorted(got), sorted(want))
    pt = _printout_tolerance()
    for name, ref_bytes in want.items():
        if got[name] == ref_bytes:
            continue
        q = pt.ratio(ref_bytes, got[name])
        assert q is not None and q <= rtol, (name, q, rtol)


def _pe_imports(path: str) -> list[str]:
    """The DLLs a Windows executable names in its import and delay-import
    tables, read from the PE file itself (a bare runner has no dumpbin)."""
    import struct

    data = Path(path).read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    n_sections = struct.unpack_from("<H", data, pe + 6)[0]
    opt = pe + 24
    sections = opt + struct.unpack_from("<H", data, pe + 20)[0]

    def offset(rva):
        for k in range(n_sections):
            s = sections + 40 * k
            vsize, va, _, raw = struct.unpack_from("<IIII", data, s + 8)
            if va <= rva < va + max(vsize, 1):
                return rva - va + raw
        raise ValueError(rva)

    names = []
    # (data directory, descriptor size, offset of its name RVA): the import
    # table and the delay-import table (the OpenBLAS DLL is delay-loaded)
    for entry, size, name_at in ((1, 20, 12), (13, 32, 4)):
        rva = struct.unpack_from("<I", data, opt + 112 + 8 * entry)[0]
        if not rva:
            continue
        o = offset(rva)
        while name_rva := struct.unpack_from("<I", data, o + name_at)[0]:
            n = offset(name_rva)
            names.append(data[n : data.index(b"\0", n)].decode("ascii"))
            o += size
    return names


def test_no_python_anywhere_in_the_executable():
    if sys.platform == "win32":
        dlls = _pe_imports(EXE)
        assert dlls, "no imports read"
        assert not any("python" in d.lower() for d in dlls), dlls
    else:
        # macOS (momwire#1559) has otool where Linux has ldd
        tool = ["otool", "-L"] if sys.platform == "darwin" else ["ldd"]
        ldd = subprocess.run([*tool, EXE], capture_output=True, text=True, check=True)
        assert "python" not in ldd.stdout.lower(), ldd.stdout
    blob = Path(EXE).read_bytes().lower()
    for word in (
        b"libpython",
        b"pyconfig",
        b"py_initialize",
        b"site-packages",
        b"python",
    ):
        assert word not in blob, word


@pytest.mark.parametrize(
    "deck",
    [DIPOLE, REFUSES, RAISES, EXAMPLE3.with_name("EXAMPLE3_EN.nec"), BURIED],
    ids=["served", "refused", "raised", "gmo", "buried"],
)
def test_a_deck_answers_as_the_launcher(deck, tmp_path):
    _skip_unserved(deck)
    _same(*_both([deck.name, "x.out"], tmp_path))


@pytest.mark.parametrize(
    "argv",
    [
        ["only-one.nec"],
        ["a.nec", "b.out", "c"],
        ["-", "-"],
        ["x.nec", "-"],
    ],
    ids=["one argument", "three arguments", "streaming", "streaming out"],
)
def test_the_command_line_edges(argv, tmp_path):
    exe, ref, de, dl = _both(argv, tmp_path)
    _same(exe, ref, de, dl)
    assert exe.stderr.strip() == ref.stderr.strip()


def test_the_version_line_marks_the_executable(tmp_path):
    """The launcher's line, NAME suffixed `-standalone-<variant>` (momwire#1831):
    nothing else differs, and neither writes a file or a word on stderr."""
    exe, ref, de, dl = _both(["-version"], tmp_path)
    assert exe.returncode == ref.returncode == 0
    assert_standalone_line(exe.stdout, ref.stdout)
    assert exe.stderr.strip() == ref.stderr.strip()
    assert sorted(p.name for p in de.iterdir()) == sorted(p.name for p in dl.iterdir())


def _cards(deck: Path) -> bytes:
    """A deck's cards before its EN."""
    data = deck.read_bytes()
    return data[: data.rindex(b"EN")]


_ONE = _cards(DIPOLE) + b"NX\n"
_STREAMS = {
    "empty": b"",
    "two structures, no EN": _ONE + _ONE,
    "EN closes it": _ONE + DIPOLE.read_bytes() + _ONE,
    "a refusal mid-stream": REFUSES.read_bytes().replace(b"\nEN", b"\nNX") + _ONE,
    "an exception mid-stream": _ONE + _cards(RAISES) + b"NX\n" + _ONE,
    "stdin closes mid-structure": _ONE + _cards(DIPOLE)[:120],
    "blank lines after the last NX": _ONE + b"\n  \r\n",
    "CRLF": (_ONE + _ONE).replace(b"\n", b"\r\n"),
    "bare CR": (_ONE + _ONE).replace(b"\n", b"\r"),
    "starts on NX": b"NX\n" + _ONE,
    "latin-1 comment": b"CM \xb5 \xe9\n" + _ONE,
    "a buried structure": _cards(BURIED) + b"NX\n" + _ONE,
}


@pytest.mark.parametrize("stream", list(_STREAMS.values()), ids=list(_STREAMS))
def test_the_streaming_call(stream, tmp_path):
    """SimNEC's `- -` (momwire#1512): the same printouts on stdout, nothing
    on stderr, exit 0, no file written."""
    if stream == _STREAMS["a refusal mid-stream"]:
        _skip_unserved(REFUSES)
    runs = []
    for name, prog in (("exe", EXE), ("launcher", _launcher())):
        d = tmp_path / name
        d.mkdir()
        runs.append(
            subprocess.run(
                [prog, "-", "-"], cwd=d, input=stream, capture_output=True, check=False
            )
        )
        assert list(d.iterdir()) == []
    exe, ref = runs
    assert (
        (exe.returncode, exe.stdout) == (ref.returncode, ref.stdout) == (0, ref.stdout)
    )
    assert exe.stderr == b""


def test_the_streaming_call_answers_each_structure_before_the_next(tmp_path):
    """SimNEC's lockstep, through real pipes: one structure written, its
    printout read up to its NX echo before the next is written -- with the
    second line break of a CRLF arriving only with the next structure."""
    sys.path.insert(0, str(ROOT / "scripts" / "core_split"))
    import stream_compare as sc

    crlf = _ONE.replace(b"\n", b"\r\n")
    data = crlf + crlf
    segments = []
    for prog in (EXE, _launcher()):
        writes = [crlf[:-1], b"\n" + crlf]
        r = sc.lockstep([prog], data, dict(os.environ), tmp_path, 120, writes)
        assert r["states"] == ["nx", "nx", "close:eof"], r["states"]
        assert r["rc"] == 0
        segments.append(r["segments"])
    assert segments[0] == segments[1]
    whole = subprocess.run(
        [EXE, "-", "-"], input=data, capture_output=True, check=False
    ).stdout
    assert b"".join(segments[0]) == whole


@pytest.mark.parametrize(
    "stdin_text",
    [
        "EXAMPLE3.inp\nEXAMPLE3.out\n",
        '  "EXAMPLE3.inp"  \r\n\t"EXAMPLE3.out"\r\n',
        "EXAMPLE3.inp\r\nEXAMPLE3.out",  # no final newline
        "EXAMPLE3_EN.nec\nEXAMPLE3.out\nignored\n",
        "EXAMPLE3.inp\n",  # one name
        "EXAMPLE3.inp\n\nEXAMPLE3.out\n",  # a blank line ends it
        "",  # nothing
        "missing.inp\nm.out\n",
        "node_gap_two_sources.nec\nd.out\n",  # a deck with EN, no .GMO
    ],
    ids=[
        "plain",
        "quoted and padded",
        "no final newline",
        "a third line",
        "one name",
        "blank line",
        "empty",
        "missing deck",
        "deck with EN",
    ],
)
def test_the_stdin_form(stdin_text, tmp_path):
    _same(*_both([], tmp_path, stdin_text=stdin_text))


@pytest.mark.parametrize(
    "deck",
    ["missing.nec", "./sub//missing.nec", "sub/", "sub"],
    ids=["missing", "path spelling", "directory slash", "directory"],
)
def test_an_unreadable_deck(deck, tmp_path):
    _same(*_both([deck, "x.out"], tmp_path, prepare=lambda d: (d / "sub").mkdir()))


@pytest.mark.parametrize(
    "out",
    ["nodir/x.out", "sub"],
    ids=["no such directory", "a directory"],
)
def test_an_unwritable_printout(out, tmp_path):
    _same(*_both([DIPOLE.name, out], tmp_path, prepare=lambda d: (d / "sub").mkdir()))


def test_an_unwritable_gmo(tmp_path):
    """The `.GMO` file cannot be written (a directory holds its name): the
    shell's last line of defence writes the INTERNAL ERROR printout naming
    the OSError, with the deck's echo."""
    exe, ref, de, dl = _both(
        ["EXAMPLE3_EN.nec", "x.out"],
        tmp_path,
        prepare=lambda d: (d / "x.GMO").mkdir(),
    )
    _same(exe, ref, de, dl)
    # opening a directory to write is EISDIR on POSIX, EACCES on Windows
    kind = b"PermissionError" if sys.platform == "win32" else b"IsADirectoryError"
    assert kind in (de / "x.out").read_bytes()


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
    """An exception from the C++ side (memory, ...) is `_shell`'s last line of
    defence: the refusal printout with the deck's echo, never a crash."""
    from momwire.dropin.nec5 import _printout, _shell

    out = tmp_path / "x.out"
    r = subprocess.run(
        [EXE, str(DIPOLE), str(out)],
        env=dict(os.environ, MW_EXE_FAIL=fail),
        capture_output=True,
        check=False,
    )
    assert r.returncode == 0
    want = tmp_path / "want.out"
    text = DIPOLE.read_bytes().decode("latin-1")
    _shell.write_printout(want, _printout.render_refusal(text, line, basis=BASIS))
    got = out.read_bytes()
    # the header's engine stamp is the executable's; the rest is the frame
    assert got.split(b"\r\n")[2:] == want.read_bytes().split(b"\r\n")[2:]
    assert line.encode() in got


# --- MOMWIRE_TIMES -------------------------------------------------------------

TIMED_BURIED = FIXTURES / "momwire_times" / "buried_radials.nec"


@pytest.mark.parametrize("deck", [DIPOLE, TIMED_BURIED], ids=["dipole", "buried"])
def test_momwire_times_is_honoured_as_the_launcher_honours_it(deck, tmp_path):
    """MOMWIRE_TIMES=1: the executable and the launcher each fill MATRIX
    TIMING and RUN TIME with measured seconds and write one `times:` line on
    stderr; every other byte is the untimed printout's. Off, they write the
    zeros (the corpus gates hold that)."""
    _skip_unserved(deck)
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    off = tmp_path / "off"
    off.mkdir()
    shutil.copy(deck, off / deck.name)
    subprocess.run([EXE, deck.name, "x.out"], cwd=off, check=True, capture_output=True)
    untimed = (off / "x.out").read_bytes().decode("latin-1")
    assert tc.printout_timing(untimed) == ([(0.0, 0.0)], [0.0])

    for name, prog in (("exe", EXE), ("launcher", _launcher())):
        d = tmp_path / name
        d.mkdir()
        shutil.copy(deck, d / deck.name)
        run = subprocess.run(
            [prog, deck.name, "x.out"],
            cwd=d,
            env=dict(os.environ, MOMWIRE_TIMES="1"),
            capture_output=True,
            check=False,
        )
        assert run.returncode == 0, run.stderr
        printout = (d / "x.out").read_bytes().decode("latin-1")
        assert tc.zero_timing(printout) == untimed, name
        (line,) = tc.times_lines(run.stderr)
        assert line["runs"] == 1 and line["fill_ms"] > 0.0, (name, line)
        ((fill, factor),), (run_time,) = tc.printout_timing(printout)
        assert fill > 0.0 or line["fill_ms"] < 0.5, (name, line)
        assert fill + factor <= run_time + 1e-3, name
        assert run_time * 1e3 <= line["total_ms"] + 1.0, (name, line)
        (env,), phases, wall = tc.timed_extras(printout)
        assert (phases, wall) == (5, 1), name
        assert env[3].startswith("THREADS = "), (name, env)
        if name == "exe":
            assert line["route"] == "cxx" and line["start_ms"] > 0.0, line
            assert abs(fill * 1e3 - line["fill_ms"]) <= 0.5 + 1e-9, line


def test_momwire_times_streams_a_line_per_structure(tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    run = subprocess.run(
        [EXE, "-", "-"],
        cwd=tmp_path,
        input=_ONE + _ONE,
        env=dict(os.environ, MOMWIRE_TIMES="1"),
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0
    lines = tc.times_lines(run.stderr)
    assert [c["route"] for c in lines] == ["stream", "stream"]
    assert lines[0]["start_ms"] > 0.0 and lines[1]["start_ms"] == 0.0
    fills, runs = tc.printout_timing(run.stdout)
    assert len(fills) == 2 and runs == []


# --- the transmitted grid's store (momwire#1752 T1) ----------------------------
# These two gates held bs2's executable here until momwire#2354: a detached
# deck now takes the crossing serve, which reads no transmitted grid, so
# neither nec5 executable fills one. The store's subject lives on where the
# grid is still read, the NEC-4.2 slot's sinusoidal executable
# (tests/test_standalone_nec42.py, `test_the_transmitted_grid_*`).

MIXED = FIXTURES / "transmitted_mixed" / "m3_two_radii.nec"


LAZY_ABOVE = FIXTURES / "lazy_above" / "gn2_dipole41.nec"
LAZY_ABOVE_READER = {
    "bs2": "bspline sommerfeld remainder",
}


@pytest.mark.skipif(
    BASIS not in LAZY_ABOVE_READER,
    reason="razor2p's windows took their census already (momwire#1512)",
)
def test_the_above_remainder_fills_only_the_nodes_it_reads(tmp_path):
    """bs2's above-ground remainder reads a
    LAZY grid: a census of the block's and the graded pairs' reads names the
    nodes, and only those are filled (a node is its own contour, so its value
    is the whole grid's). Every read is checked finite (a node not filled
    reads NaN), the printout is the eager grid's (MOMWIRE_SOMM_LAZY=0) and the
    launcher's byte for byte."""
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    def run(prog, name, **extra):
        env = dict(
            os.environ,
            MOMWIRE_SOMM_CACHE_DIR=str(tmp_path / f"store-{name}"),
            MOMWIRE_SOMM_CACHE="1",
            MOMWIRE_TIMES="1",
            **extra,
        )
        r = subprocess.run(
            [prog, str(LAZY_ABOVE), str(tmp_path / f"{name}.out")],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        text = (tmp_path / f"{name}.out").read_bytes().decode("latin-1")
        return tc.zero_timing(text), r.stderr.decode("latin-1")

    lazy, err = run(EXE, "lazy", MOMWIRE_SOMM_LAZY_CHECK="1")
    assert f"LAZY_CHECK ok: {LAZY_ABOVE_READER[BASIS]}" in err, err
    eager, _ = run(EXE, "eager", MOMWIRE_SOMM_LAZY="0")
    assert lazy == eager
    ref, _ = run(_launcher(), "ref")
    assert lazy == ref


# --- the above masters' layout in the store key (momwire#2298) ----------------


def _fnv1a(b: bytes) -> int:
    h = 1469598103934665603
    for c in b:
        h = ((h ^ c) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _resealed(body: bytes) -> bytes:
    return body + _fnv1a(body).to_bytes(8, "little")


def test_an_above_master_of_another_layout_is_not_read(tmp_path):
    """The executable's above masters carry the grid layout (momwire#2298:
    the soil-keyed grazing band is layout 2) after the build's tag, in a
    MWSOMMGRID3 file whose name hashes it too. A file of the same name that
    says layout 1, or the pre-#2298 MWSOMMGRID2 shape with no layout field,
    is a miss: the run fills its nodes again (MOMWIRE_TIMES counts a build),
    writes its own file back, and prints the launcher's bytes."""
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    store = tmp_path / "store"
    env = dict(os.environ, MOMWIRE_SOMM_CACHE_DIR=str(store), MOMWIRE_SOMM_CACHE="1")
    ref = subprocess.run(
        [_launcher(), str(LAZY_ABOVE), str(tmp_path / "ref.out")],
        cwd=tmp_path,
        env=dict(env, MOMWIRE_SOMM_CACHE_DIR=str(tmp_path / "ref-store")),
        capture_output=True,
        check=False,
    )
    assert ref.returncode == 0, ref.stderr
    want = (tmp_path / "ref.out").read_bytes()

    def exe_run(name):
        r = subprocess.run(
            [EXE, str(LAZY_ABOVE), str(tmp_path / f"{name}.out")],
            cwd=tmp_path,
            env=dict(env, MOMWIRE_TIMES="1"),
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        got = (tmp_path / f"{name}.out").read_bytes().decode("latin-1")
        assert tc.zero_timing(got).encode("latin-1") == want, name
        (line,) = tc.times_lines(r.stderr)
        return line

    cold = exe_run("cold")
    masters = sorted((store / "exe").glob("*/master-*.grid"))
    assert masters and cold["ground_built"] > 0, cold
    stamps = [m.read_bytes() for m in masters]
    magic = b"MWSOMMGRID3\n"
    at = []
    for b in stamps:
        assert b.startswith(magic), b[:16]
        tl = int.from_bytes(b[len(magic) : len(magic) + 8], "little")
        k = len(magic) + 8 + tl
        assert int.from_bytes(b[k : k + 8], "little") == 3  # GRID_LAYOUT
        at.append(k)
    assert exe_run("warm")["ground_built"] == 0

    old_shapes = {
        "layout 1": lambda b, k: _resealed(
            b[:k] + (1).to_bytes(8, "little") + b[k + 8 : -8]
        ),
        "MWSOMMGRID2": lambda b, k: _resealed(
            b"MWSOMMGRID2\n" + b[len(magic) : k] + b[k + 8 : -8]
        ),
    }
    for name, shape in old_shapes.items():
        for m, b, k in zip(masters, stamps, at, strict=True):
            m.write_bytes(shape(b, k))
        again = exe_run(name.replace(" ", "_"))
        assert again["ground_built"] > 0, (name, again)
        assert [m.read_bytes() for m in masters] == stamps, name


# --- the near-interface sheets' store (the perf-1028 study) -------------------

NEAR_BURIED = FIXTURES / "near_buried_1653" / "d1_buried_dipole.nec5.nec"


def test_the_near_field_sheets_are_stored_and_move_no_byte(tmp_path):
    """A buried deck's near field above and below the plane reads the
    designed near-interface tables, whose sheets Python keeps in process
    across renders; the executable keeps them in its Sommerfeld store. Run
    cold, the store holds `nisheet-*.grid`; a second run reads every one
    (MOMWIRE_TIMES counts no build) and leaves the files as they were; a
    damaged file is a miss, refilled to the same bytes; every printout is the
    launcher's."""
    sys.path.insert(0, str(ROOT / "tests"))
    import times_check as tc

    store = tmp_path / "store"
    env = dict(os.environ, MOMWIRE_SOMM_CACHE_DIR=str(store), MOMWIRE_SOMM_CACHE="1")
    ref = subprocess.run(
        [_launcher(), str(NEAR_BURIED), str(tmp_path / "ref.out")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
    )
    assert ref.returncode == 0, ref.stderr
    want = (tmp_path / "ref.out").read_bytes()

    def exe_run(name):
        r = subprocess.run(
            [EXE, str(NEAR_BURIED), str(tmp_path / f"{name}.out")],
            cwd=tmp_path,
            env=dict(env, MOMWIRE_TIMES="1"),
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        got = (tmp_path / f"{name}.out").read_bytes().decode("latin-1")
        assert tc.zero_timing(got).encode("latin-1") == want, name
        (line,) = tc.times_lines(r.stderr)
        return line

    cold = exe_run("cold")
    sheets = sorted((store / "exe").glob("*/nisheet-*.grid"))
    assert sheets, sorted(p.name for p in store.rglob("*"))
    stamps = [p.read_bytes() for p in sheets]
    warm = exe_run("warm")
    assert cold["ground_built"] > 0 and warm["ground_built"] == 0, (cold, warm)
    assert warm["ground_disk"] >= len(sheets), warm
    assert [p.read_bytes() for p in sheets] == stamps
    sheets[0].write_bytes(stamps[0][:-9] + b"\0" * 9)
    exe_run("damaged")
    assert [p.read_bytes() for p in sheets] == stamps


# --- the huge-page allocator's bookkeeping (Linux) --------------------------------

# A preloaded shim: after every large anonymous mmap (a block of 4 MiB and up
# is one), the next four 48-byte mallocs -- a std::map node's size -- come
# back on a 2 MiB boundary, as glibc's malloc now and then places one. The
# executable's bookkeeping node for that block is then such a node.
_ALIGN_SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/types.h>
extern void *__libc_malloc(size_t);
extern void *__libc_memalign(size_t, size_t);
static int pending;
void *mmap(void *a, size_t len, int prot, int flags, int fd, off_t off) {
    static void *(*real)(void *, size_t, int, int, int, off_t);
    if (!real) real = (void *(*)(void *, size_t, int, int, int, off_t))dlsym(RTLD_NEXT, "mmap");
    if (len >= ((size_t)6 << 20) && (flags & MAP_ANONYMOUS)) pending = 4;
    return real(a, len, prot, flags, fd, off);
}
void *malloc(size_t n) {
    if (n == 48 && pending > 0) {
        pending--;
        return __libc_memalign((size_t)2 << 20, n);
    }
    return __libc_malloc(n);
}
"""

# A free-space dipole big enough that its matrix is a block of 4 MiB and up.
_BIG_DIPOLE = (
    "CM free-space dipole, 601 segments\nCE\nGW 1 601 0 0 -5 0 0 5 0.001\nGE 0\n"
    "FR 0 1 0 0 14.0 0\nEX 0 1 301 0 1 0\nXQ\nEN\n"
)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the allocator is Linux's"
)
def test_a_bookkeeping_node_on_a_huge_page_boundary_does_not_deadlock(tmp_path):
    """The executable maps each block of 4 MiB and up on its own and keeps a
    map of them under a mutex. Freeing a block erased its node under that
    mutex, the node's free went back through the executable's operator
    delete, and a node on a 2 MiB boundary passed the block test and locked
    the mutex again: the run hung for good, every thread in a futex wait.
    With the shim forcing that boundary the run must still answer, and
    answer as it does without it."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler for the shim")
    shim = tmp_path / "align_shim.so"
    src = tmp_path / "align_shim.c"
    src.write_text(_ALIGN_SHIM)
    subprocess.run(
        [cc, "-shared", "-fPIC", "-O2", "-o", str(shim), str(src), "-ldl"], check=True
    )
    (tmp_path / "big.nec").write_text(_BIG_DIPOLE, newline="")
    env = dict(os.environ, MOMWIRE_THREADS="1")
    plain = subprocess.run(
        [EXE, "big.nec", "plain.out"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=120,
    )
    assert plain.returncode == 0, plain.stderr
    shimmed = subprocess.run(
        [EXE, "big.nec", "shim.out"],
        cwd=tmp_path,
        env=dict(env, LD_PRELOAD=str(shim)),
        capture_output=True,
        timeout=120,
    )
    assert shimmed.returncode == 0, shimmed.stderr
    assert (tmp_path / "shim.out").read_bytes() == (tmp_path / "plain.out").read_bytes()


# --- momwire#1860's levers, on (reach 9: the executables run them) ----------------

_LEVERS_1860 = (
    "MOMWIRE_X_FACTORED_COLUMNS",
    "MOMWIRE_X_HEIGHT_SHEET_RECAL",
    "MOMWIRE_X_CROSSING_ABOVE_RULE",
)

# The synthetic EFHW-like inverted L of momwire#1860 (not a user's model): a
# 3 m rod under a 10 m vertical, a 30 m top, and a 4 m counterpoise at 1 cm,
# over average ground at 3.6 MHz, 141 segments. Kept as text here, not under
# tests/fixtures, which the C++ driver tests sweep whole.
EFHW_LO_1860 = """CM EFHW-like inverted L, buried 3 m rod, 4 m counterpoise at 1 cm, GN 2 average ground
CM efhw_lo 141 segs
CE
GW 1 30 0 0 0 0 0 10 0.001
GW 2 9 0 0 0 0 0 -3 0.008
GW 3 90 0 0 10 30 0 10 0.001
GW 4 12 -0.02 0 0.01 -4 0 0.01 0.001
GE -1
GN 2 0 0 0 13 0.005
FR 0 1 0 0 3.6 0
EX 0 1 1 0 1 0
XQ
EN
"""


@pytest.mark.parametrize(
    "on", [(), _LEVERS_1860, None], ids=["off", "all three on", "defaults"]
)
def test_the_1860_levers_answer_as_the_launcher(on, tmp_path):
    """The synthetic EFHW of momwire#1860 (a buried rod under a vertical, a
    counterpoise at 1 cm: every lever fires on it) with the levers off ("0"),
    on, and unset (L1, L2 and B1 on by default, B1 since momwire#2298): the
    executable's printout is the launcher's, and line 2 names none of them on
    either side: on, each is a default; off, the printout is the one before
    its promotion. razor2p accepts crossing_above_rule and never reads it
    (momwire#1980). (L5, the opt-in crossing_table, was retired in 0.110.0,
    momwire#1878: `test_a_retired_feature_runs_as_unset`.)"""
    from momwire import _features

    def prepare(d):
        (d / "efhw_lo.nec").write_text(EFHW_LO_1860, newline="")

    if on is None:
        env = {}
    else:
        env = {var: ("1" if var in on else "0") for var in _LEVERS_1860}
    exe, ref, de, dl = _both(
        ["efhw_lo.nec", "efhw_lo.out"], tmp_path, prepare=prepare, env=env
    )
    assert exe.returncode == 0, exe.stderr
    _same(exe, ref, de, dl)
    line2 = (de / "efhw_lo.out").read_bytes().split(b"\n")[1]
    assert b"+" not in line2, line2
    assert _features.FEATURES["crossing_above_rule"].default
    assert b"+crossing_above_rule" not in line2, line2


@pytest.mark.parametrize("value", ["1", " On ", "0"])
def test_a_retired_feature_runs_as_unset(value, tmp_path):
    """MOMWIRE_X_CROSSING_TABLE (retired in 0.110.0, momwire#1878, an opt-in
    whose on path was deleted) set: the executable no longer refuses it with
    exit 2; it answers the EFHW byte for byte as with it unset, which is the
    launcher's answer too, with nothing on line 2, and an on value draws the
    registry's one-line notice on stderr, from the executable and from the
    launcher alike, while "0" is accepted quietly."""
    from momwire import _features

    var = _features.RETIRED["crossing_table"].env

    def prepare(d):
        (d / "efhw_lo.nec").write_text(EFHW_LO_1860, newline="")

    argv = ["efhw_lo.nec", "efhw_lo.out"]
    plain = subprocess.run(
        [EXE, *argv],
        cwd=_prepared(tmp_path / "plain", prepare),
        env={k: v for k, v in os.environ.items() if k != var},
        capture_output=True,
        check=False,
    )
    assert plain.returncode == 0, plain.stderr
    exe, ref, de, dl = _both(argv, tmp_path, prepare=prepare, env={var: value})
    assert exe.returncode == 0, exe.stderr
    _same(exe, ref, de, dl)
    got = (de / "efhw_lo.out").read_bytes()
    assert got == (tmp_path / "plain" / "efhw_lo.out").read_bytes()
    assert b"+" not in got.split(b"\n")[1]
    note = _features.retired_note("crossing_table") + "\n"
    # Windows writes stderr in text mode, so the line ends in CRLF there.
    assert exe.stderr.decode().replace("\r\n", "\n") == ("" if value == "0" else note)
    # The launcher (the thin client: a warm server's answer, or its one-shot
    # child) prints the same one line, and nothing for "0".
    assert ref.stderr.decode().replace("\r\n", "\n") == ("" if value == "0" else note)


def _prepared(d, prepare):
    d.mkdir()
    prepare(d)
    return d


# --- momwire#1956's crossing_sheet_retune (reach 8: the nec5 executables) -------

_RETUNE = "MOMWIRE_X_CROSSING_SHEET_RETUNE"


def _retune_decks():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_crossing_sheet_retune_1956 import DECKS as DECKS_1956

    return DECKS_1956


@pytest.mark.reach(8)
@pytest.mark.parametrize("deck", ["hub16", "deep_hub"])
@pytest.mark.parametrize("on", [False, True], ids=["off", "on"])
def test_the_sheet_retune_answers_as_the_launcher(on, deck, tmp_path):
    """The retuned sheet weights off ("0") and on: the executable's printout
    is the launcher's under the fixture gates' platform rule (byte for byte
    on Linux, PRINTOUT_RTOL_WIN32 / _MACOS elsewhere: `_same_by_platform`),
    and line 2 names the feature on both sides only when it is on (it is off
    by default). On and off print the same digits, so this cannot see the
    retune; the route tests below and the retune module's
    `test_the_launchers_route_moves_its_plan_within_its_drift` do."""
    text = _retune_decks()[deck]

    def prepare(d):
        (d / f"{deck}.nec").write_text(text, newline="")

    exe, ref, de, dl = _both(
        [f"{deck}.nec", f"{deck}.out"],
        tmp_path,
        prepare=prepare,
        env={_RETUNE: "1" if on else "0"},
    )
    assert exe.returncode == 0, exe.stderr
    _same_by_platform(exe, ref, de, dl)
    line2 = (de / f"{deck}.out").read_bytes().split(b"\n")[1]
    assert (b"+crossing_sheet_retune" in line2) == on, line2
    ref_line2 = (dl / f"{deck}.out").read_bytes().split(b"\n")[1]
    assert (b"+crossing_sheet_retune" in ref_line2) == on, ref_line2
    assert b"uncertified" not in line2, line2


def _retune_run(deck, on, tmp_path):
    """One executable run of `deck` with the retune off or on, its
    Sommerfeld store and its arrays its own: (sheets stored, Zin)."""
    import numpy as np

    d = tmp_path / f"{deck}-{on}"
    d.mkdir()
    (d / f"{deck}.nec").write_text(_retune_decks()[deck], newline="")
    (d / "arrays").mkdir()
    env = {k: v for k, v in os.environ.items() if k != _RETUNE}
    env.update(
        {
            _RETUNE: "1" if on else "0",
            "MOMWIRE_SOMM_CACHE": "1",
            "MOMWIRE_SOMM_CACHE_DIR": str(d / "store"),
            "MW_EXE_ARRAYS": str(d / "arrays"),
        }
    )
    r = subprocess.run(
        [EXE, f"{deck}.nec", f"{deck}.out"],
        cwd=d,
        env=env,
        capture_output=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    sheets = len(list((d / "store").rglob("nisheet-*.grid")))
    (i_source,) = np.fromfile(d / "arrays" / "0_i_source.bin", dtype=np.complex128)
    return sheets, 1.0 / complex(i_source)


@pytest.mark.reach(8)
@pytest.mark.parametrize("deck", ["hub16", "deep_hub"])
def test_the_sheet_retune_moves_the_executables_plan_within_its_drift(deck, tmp_path):
    """The route proof the byte gate cannot give (on and off print the same
    digits): on, the executable stores more near-interface sheets than off,
    so the retuned weights reached its census; and its input impedance, read
    at full precision from its arrays (MW_EXE_ARRAYS), moves by no more than
    the declared drift. deep_hub is where the executables measured the
    largest drift. The launcher's half of this proof (its planner's plane
    count, on the same two decks) is the retune module's
    `test_the_launchers_route_moves_its_plan_within_its_drift`."""
    from momwire import _features

    off_sheets, z_off = _retune_run(deck, False, tmp_path)
    on_sheets, z_on = _retune_run(deck, True, tmp_path)
    assert on_sheets > off_sheets, (off_sheets, on_sheets)
    drift = abs(z_on - z_off) / abs(z_off)
    assert drift <= _features.FEATURES["crossing_sheet_retune"].drift, drift


CROSSING = FIXTURES / "razor_printout_crossing" / "slant_base_source.nec"


def test_a_small_crossing_deck_reports_its_pairs_to_the_thread_policy(tmp_path):
    # momwire#1956: the size policy (`threads_for`) gives every core to a
    # buried deck with CROSSING_PAIRS above x below segment pairs or more,
    # whatever its basis count. nec5-bs2 reported none, so a crossing
    # deck under 128 basis ran on one thread. Both formulations report them
    # now, and the policy's printout is the one thread's, byte for byte.
    shutil.copy(CROSSING, tmp_path / CROSSING.name)
    env = {k: v for k, v in os.environ.items() if k != "MOMWIRE_THREADS"}
    r = subprocess.run(
        [EXE, CROSSING.name, "policy.out"],
        cwd=tmp_path,
        env=dict(env, MW_EXE_TIMES="1"),
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(
        r"cxx: size n_basis (\d+), crossing pairs (\d+), below pairs", r.stderr
    )
    assert m, r.stderr
    assert int(m[1]) < 128 and int(m[2]) >= 64, m[0]
    subprocess.run(
        [EXE, CROSSING.name, "one.out"],
        cwd=tmp_path,
        env=dict(env, MOMWIRE_THREADS="1"),
        capture_output=True,
        check=True,
    )
    policy = (tmp_path / "policy.out").read_bytes()
    assert policy == (tmp_path / "one.out").read_bytes()


# --- momwire#1971: razor2p's fill-pair reuse (reach 8: nec5-razor2p runs it) ---

# Synthetic decks past the reuse's small-deck thresholds
# (`_razor_pair_reuse_core.h`: SMALL_DECK_SEGS_FREE 400 in free space and
# over the PEC image, SMALL_DECK_SEGS_GROUND 100 over a finite ground), below
# which the reuse steps aside and on would equal off by construction: two
# parallel 201-segment dipoles (402 segments) in free space and over a
# perfect ground, two 61-segment ones (122) over the composing Sommerfeld
# ground.
_REUSE_DECKS_1971 = {
    "free": (
        "CM momwire#1971: two parallel dipoles, free space, 402 segments\nCE\n"
        "GW 1 201 0 -5 10 0 5 10 0.001\nGW 2 201 3 -5 10 3 5 10 0.001\nGE 0\n"
        "EX 0 1 101 0 1 0\nFR 0 1 0 0 14.0 0\nXQ\nEN\n"
    ),
    "pec": (
        "CM momwire#1971: two parallel dipoles over a perfect ground, 402 segments\n"
        "CE\nGW 1 201 0 -5 8 0 5 8 0.001\nGW 2 201 3 -5 8 3 5 8 0.001\nGE 1\n"
        "GN 1\nEX 0 1 101 0 1 0\nFR 0 1 0 0 14.0 0\nXQ\nEN\n"
    ),
    "sommerfeld": (
        "CM momwire#1971: two parallel dipoles over Sommerfeld ground, 122 segments\n"
        "CE\nGW 1 61 0 -2.5 6 0 2.5 6 0.001\nGW 2 61 2 -2.5 6 2 2.5 6 0.001\n"
        "GE 0\nGN 0 0 0 0 13.0 -50.0\nEX 0 1 31 0 1 0\nFR 0 1 0 0 28.5 0\nXQ\nEN\n"
    ),
}

# `\r?`: the MinGW-w64 builds' stderr is in text mode, so the line ends CRLF.
_REUSE_LINE = re.compile(
    r"^cxx: reuse plans built (\d+), declined (\d+), found (\d+)\r?$", re.M
)


def _reuse_counts(stderr: bytes) -> tuple[int, int, int]:
    """MW_EXE_TIMES's reuse line: (built, declined, found), process totals."""
    m = _REUSE_LINE.search(stderr.decode("latin-1"))
    assert m, stderr
    return int(m[1]), int(m[2]), int(m[3])


def _reuse_ran(built: int, declined: int) -> bool:
    """The gate's proof that the reuse RAN: a plan built that did not come
    back declined. A declined plan fills as off, so counting it would let an
    executable whose every plan declines agree with the launcher by not
    running (`test_razor_pair_reuse_gate_does_not_count_a_declined_plan`)."""
    return built - declined >= 1


# The one fill-reuse switch every executable takes (momwire#2063 step 4);
# line 2 names it, as Python's stamp does. The per-family variables went in
# 0.100.0 (`test_a_removed_reuse_variable_is_refused`).
_REUSE_VARS_1971 = ("MOMWIRE_X_PAIR_REUSE",)


def _no_reuse_vars(monkeypatch):
    for var in _REUSE_VARS_1971:
        monkeypatch.delenv(var, raising=False)


@pytest.mark.skipif(BASIS != "razor2p", reason="razor2p's feature")
@pytest.mark.parametrize("var", _REUSE_VARS_1971)
@pytest.mark.parametrize("ground", sorted(_REUSE_DECKS_1971))
def test_razor_pair_reuse_runs_as_the_launcher(ground, var, tmp_path, monkeypatch):
    """Reach 8 covers the nec5 executables (levels 6 to 8). On ("1") and
    off ("0"), the executable's printout is the
    launcher's byte for byte, line 2 naming `pair_reuse` on both sides only
    when it is on. The executable and the launcher share the
    C++ core, so that alone cannot catch a fault in the core: the reuse is
    also shown to RUN (MW_EXE_TIMES's reuse line: a plan built that did not
    decline when on, none built when off) and on is held to off byte for
    byte except line 2 (the reuse moves Zin ~1e-13 here, far under a
    printed digit)."""
    _no_reuse_vars(monkeypatch)
    stamp = b" +pair_reuse"
    name = f"reuse_{ground}.nec"

    def prepare(d):
        (d / name).write_text(_REUSE_DECKS_1971[ground], newline="")

    lines = {}
    for state in ("1", "0"):
        run = tmp_path / state
        run.mkdir()
        exe, ref, de, dl = _both(
            [name, "reuse.out"],
            run,
            prepare=prepare,
            env={var: state, "MW_EXE_TIMES": "1"},
        )
        assert exe.returncode == 0, exe.stderr
        _same(exe, ref, de, dl)
        assert b"is deprecated" not in exe.stderr, exe.stderr
        built, declined, found = _reuse_counts(exe.stderr)
        if state == "1":
            assert _reuse_ran(built, declined), (built, declined, found)
        else:
            assert built == 0 and found == 0, (built, declined, found)
        lines[state] = (de / "reuse.out").read_bytes().split(b"\n")
        assert (b"+" in lines[state][1]) == (state == "1"), lines[state][1]
    on, off = lines["1"], lines["0"]
    assert on[1].rstrip() == off[1].rstrip() + stamp, (on[1], off[1])
    # line 3 says it was used (momwire#2186), on both sides (`_same`); off,
    # it is the blank it always was
    assert on[2] == b" momwire: pair_reuse used\r", on[2]
    assert off[2] == b"\r", off[2]
    assert on[:1] + on[3:] == off[:1] + off[3:]


# nec5-bs2's one fill-reuse switch, which turns on the census
# (`_bspline_pair_reuse_core.h`) and the same-edge Toeplitz form.
_BS2_REUSE_ENVS = {
    "whole": ({"MOMWIRE_X_PAIR_REUSE": "1"}, b" +pair_reuse"),
}


# bs2's census steps aside under 200 segments (`SMALL_DECK_SEGS`,
# `_bspline_pair_reuse_core.h`), one threshold on every ground, so its
# Sommerfeld deck is two 101-segment dipoles (202) where razor2p's is 122.
_BS2_REUSE_DECKS = {
    "free": _REUSE_DECKS_1971["free"],
    # Past the tensor's 256 MB (9 x 16 x N^2 B, N > 1365): the chunked fill,
    # whose direct windows assemble from the class values (momwire#2166).
    "free_chunked": (
        "CM momwire#2063: two parallel dipoles, free space, 1402 segments\nCE\n"
        "GW 1 701 0 -5 10 0 5 10 0.001\nGW 2 701 3 -5 10 3 5 10 0.001\nGE 0\n"
        "EX 0 1 351 0 1 0\nFR 0 1 0 0 14.0 0\nXQ\nEN\n"
    ),
    "pec": _REUSE_DECKS_1971["pec"],
    "sommerfeld": (
        "CM momwire#2063: two parallel dipoles over Sommerfeld ground, 202 segments\n"
        "CE\nGW 1 101 0 -2.5 6 0 2.5 6 0.001\nGW 2 101 2 -2.5 6 2 2.5 6 0.001\n"
        "GE 0\nGN 0 0 0 0 13.0 -50.0\nEX 0 1 51 0 1 0\nFR 0 1 0 0 28.5 0\nXQ\nEN\n"
    ),
}


# MW_EXE_TIMES's count of the chunked fill's windows assembled from the class
# values (momwire#2166, `route_bs2.cpp`'s `reuse_outcome`), process totals.
_BS2_WINDOWS = re.compile(
    r"^cxx: reuse last fill windows from the class values (\d+) tiled, (\d+) whole"
    r"(?:, image (\d+) tiled, (\d+) whole)?\r?$",
    re.M,
)


def _no_bs2_reuse_vars(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_PAIR_REUSE", raising=False)


def _coeffs(arrays: Path) -> bytes:
    """Every finished run's coefficients (MW_EXE_ARRAYS), in run order."""
    return b"".join(p.read_bytes() for p in sorted(arrays.glob("*_coeffs.bin")))


@pytest.mark.skipif(BASIS != "bs2", reason="nec5-bs2's reuse")
@pytest.mark.parametrize("spelling", sorted(_BS2_REUSE_ENVS))
@pytest.mark.parametrize("ground", sorted(_BS2_REUSE_DECKS))
def test_bs2_pair_reuse_runs_as_the_launcher(ground, spelling, tmp_path, monkeypatch):
    """bs2's C++ fill runs the census and the same-edge Toeplitz form
    (momwire#2063), as the Python route does. On, the executable's printout is the launcher's
    byte for byte, line 2 naming what is on; the census RAN (a plan built
    that did not decline); and on is held to off byte for byte except line
    2. Off (unset), no plan is built."""
    _no_bs2_reuse_vars(monkeypatch)
    env_on, stamp = _BS2_REUSE_ENVS[spelling]
    name = f"reuse_{ground}.nec"

    def prepare(d):
        (d / name).write_text(_BS2_REUSE_DECKS[ground], newline="")

    lines = {}
    for state in ("on", "off"):
        run = tmp_path / state
        run.mkdir()
        env = dict(env_on if state == "on" else {}, MW_EXE_TIMES="1")
        exe, ref, de, dl = _both([name, "reuse.out"], run, prepare=prepare, env=env)
        assert exe.returncode == 0, exe.stderr
        _same_by_platform(exe, ref, de, dl)
        built, declined, found = _reuse_counts(exe.stderr)
        windows = _BS2_WINDOWS.search(exe.stderr.decode("latin-1"))
        if state == "on":
            assert _reuse_ran(built, declined), (built, declined, found)
            direct = int(windows[1]) + int(windows[2]) if windows else 0
            if ground == "free_chunked":
                # momwire#2166: the chunked fill assembled its windows from
                # the class values (the fused route), not from a gathered
                # window.
                assert direct >= 1, exe.stderr
            else:
                # Under the tensor's budget the direct block is one window
                # of every row assembled from the class values (momwire#2063,
                # `compute_Z_tensor_reuse`), the tensor never gathered.
                assert direct == 1, exe.stderr
            # momwire#2063 step 2a: over a ground the image block's windows.
            if not ground.startswith("free"):
                assert windows and windows[3] is not None, exe.stderr
                assert int(windows[3]) + int(windows[4]) >= 1, exe.stderr
        else:
            assert built == 0 and found == 0, (built, declined, found)
            assert windows is None, exe.stderr
        lines[state] = (de / "reuse.out").read_bytes().split(b"\n")
        assert b"NEC ERROR" not in lines[state][0]
    on, off = lines["on"], lines["off"]
    assert on[1].rstrip() == off[1].rstrip() + stamp, (on[1], off[1])
    # line 3 says it was used (momwire#2186), on both sides (`_same`)
    assert on[2] == b" momwire: pair_reuse used\r", on[2]
    assert off[2] == b"\r", off[2]
    # The rest is the same answer: byte for byte on Linux, within this
    # platform's bar elsewhere (the two routes sum the close pairs in a
    # different order, and /fp:fast may reassociate each).
    rest_on, rest_off = on[:1] + on[3:], off[:1] + off[3:]
    rtol = _printout_rtol()
    if rtol is None or rest_on == rest_off:
        assert rest_on == rest_off
    else:
        q = _printout_tolerance().ratio(b"\n".join(rest_off), b"\n".join(rest_on))
        assert q is not None and q <= rtol, (q, rtol)


# momwire#2237 step 6: `pair_reuse` keys bs2's buried cross family on its
# node-pair triples (`_bspline_crossing_core.cpp`'s `main_split`). The deck
# is the fixture gates' (every level's `exe_compare.py --standalone` over
# tests/fixtures), carrying its own `CM momwire: pair_reuse` card: eight
# radials sloping into the soil, written at full precision so that their
# rotated twins key together.
_CROSS_DECK = FIXTURES / "bs2_buried_cross_reuse_2237" / "radial8_pair_reuse.nec"
# MW_EXE_TIMES's count of the crossing main sandwiches keyed and declined
# (`route_bs2.cpp`'s `cross_keyed`), process totals.
_CROSS_LINE = re.compile(r"^cxx: cross family keyed (\d+), declined (\d+)\r?$", re.M)


@pytest.mark.skipif(BASIS != "bs2", reason="bs2's buried cross family")
def test_bs2_pair_reuse_keys_the_buried_cross_family(tmp_path, monkeypatch):
    """The card on: the launcher's printout (its bytes on Linux, this
    platform's bar elsewhere), line 2 naming +pair_reuse, line 3 saying the
    cross family was keyed, and the keyed main sandwich RAN (a keyed count,
    no decline). MOMWIRE_X_PAIR_REUSE=0 beats the card: nothing keyed, no
    stamp, no note, and the launcher's printout still."""
    _no_bs2_reuse_vars(monkeypatch)
    name = _CROSS_DECK.name

    def prepare(d):
        shutil.copy(_CROSS_DECK, d / name)

    for state in (None, "0"):
        run = tmp_path / str(state)
        run.mkdir()
        env = {"MW_EXE_TIMES": "1"}
        if state is not None:
            env["MOMWIRE_X_PAIR_REUSE"] = state
        exe, ref, de, dl = _both([name, "cross.out"], run, prepare=prepare, env=env)
        assert exe.returncode == 0, exe.stderr
        _same_by_platform(exe, ref, de, dl)
        counts = _CROSS_LINE.search(exe.stderr.decode("latin-1"))
        assert counts, exe.stderr
        lines = (de / "cross.out").read_bytes().split(b"\n")
        assert b"NEC ERROR" not in lines[0]
        if state is None:
            assert int(counts[1]) >= 1 and int(counts[2]) == 0, counts[0]
            assert lines[1].rstrip().endswith(b" +pair_reuse"), lines[1]
            assert lines[2].rstrip(b"\r") == (
                b" momwire: pair_reuse used (buried cross family keyed)"
            ), lines[2]
        else:
            assert int(counts[1]) == int(counts[2]) == 0, counts[0]
            assert b"+" not in lines[1], lines[1]
            assert lines[2].rstrip(b"\r") == b"", lines[2]


# momwire#2063 step 2a: a deck whose image pairs share classes between
# edges (a vertical stack of equal dipoles) and whose image weights read the
# tangent's z-flip (a sloping wire beside them), past bs2's 200 segments.
_BS2_IMAGE_DECK = (
    "CM momwire#2063 step 2a: a stack of four dipoles and a sloping wire\nCE\n"
    "GW 1 51 0 -2.5 4.0 0 2.5 4.0 0.001\nGW 2 51 0 -2.5 6.3 0 2.5 6.3 0.001\n"
    "GW 3 51 0 -2.5 8.6 0 2.5 8.6 0.001\nGW 4 51 0 -2.5 10.9 0 2.5 10.9 0.001\n"
    "GW 5 31 3.0 -1.5 3.0 3.0 1.5 5.5 0.001\nGE {ge}\n{gn}"
    "EX 0 1 26 0 1 0\nFR 0 1 0 0 28.5 0\nXQ\nEN\n"
)
_BS2_IMAGE_GROUNDS = {
    "pec": ("1", "GN 1\n"),
    "sommerfeld": ("0", "GN 0 0 0 0 13.0 -50.0\n"),
}


def _python_i_source(text, monkeypatch, on):
    """The launcher's route in process (`_shell.render_files`, bs2), its
    source current at full precision, as `exe_arrays_hook` reads it."""
    from momwire.dropin.nec5 import _serve, _shell

    if on:
        monkeypatch.setenv("MOMWIRE_X_PAIR_REUSE", "1")
    else:
        monkeypatch.delenv("MOMWIRE_X_PAIR_REUSE", raising=False)
    seen = []
    orig = _serve._port_state

    def port_state(*a, **k):
        seen.append(orig(*a, **k))
        return seen[-1]

    monkeypatch.setattr(_serve, "_port_state", port_state)
    _shell.render_files(text, basis="bs2")
    monkeypatch.setattr(_serve, "_port_state", orig)
    (i,) = np.ravel(seen[-1].i_source)
    return complex(i)


@pytest.mark.skipif(BASIS != "bs2", reason="nec5-bs2's reuse")
@pytest.mark.parametrize("ground", sorted(_BS2_IMAGE_GROUNDS))
def test_bs2_image_reuse_is_the_launchers_at_full_precision(
    ground, tmp_path, monkeypatch
):
    """The executable's image block (momwire#2063 step 2a) against the
    Python route's, on the source current at full precision (MW_EXE_ARRAYS):
    the printout's five digits cannot see a wrong sign the drift gates
    would. On, the image windows ran; on moved Zin within the drift of off;
    and the executable's on is the launcher's on to the rounding of two
    LU routes, far under that drift."""
    from momwire import _features

    _no_bs2_reuse_vars(monkeypatch)
    ge, gn = _BS2_IMAGE_GROUNDS[ground]
    text = _BS2_IMAGE_DECK.format(ge=ge, gn=gn)
    deck = tmp_path / "image.nec"
    deck.write_text(text, newline="")
    z = {}
    for state in ("off", "on"):
        arrays = tmp_path / state
        arrays.mkdir()
        env = dict(os.environ, MW_EXE_TIMES="1", MW_EXE_ARRAYS=str(arrays))
        if state == "on":
            env["MOMWIRE_X_PAIR_REUSE"] = "1"
        r = subprocess.run(
            [EXE, deck.name, f"{state}.out"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        windows = _BS2_WINDOWS.search(r.stderr.decode("latin-1"))
        if state == "on":
            assert (
                windows
                and windows[3] is not None
                and int(windows[3]) + int(windows[4]) >= 1
            )
        (i_source,) = np.fromfile(arrays / "0_i_source.bin", dtype=np.complex128)
        z[state] = 1.0 / complex(i_source)
    drift = _features.family("pair_reuse", "bspline").drift
    assert z["on"] != z["off"]
    assert abs(z["on"] - z["off"]) / abs(z["off"]) <= drift
    z_py = 1.0 / _python_i_source(text, monkeypatch, True)
    assert abs(z["on"] - z_py) / abs(z_py) <= 1e-11, (z["on"], z_py)


# Eight wires of random place and direction over Sommerfeld ground (the
# Python gates' `_random_wires`, 15 segments each): past the finite ground's
# small-deck threshold (100 segments), so the executable BUILDS a plan, but
# its pairs are nearly all distinct, so the plan comes back declined ("too
# few shared pairs to repay the plan") and the fill runs as off.
_DECLINING_DECK_1971 = (
    "CM momwire#1971: random wires over Sommerfeld ground, 120 segments: the\n"
    "CM reuse plan is built and declines\nCE\n"
    "GW 1 15 -3.3148 -2.1055 9.2051 -5.5321 -3.8733 8.3631 0.001\n"
    "GW 2 15 -2.7221 1.8766 6.4547 -1.3016 -0.3419 4.6850 0.001\n"
    "GW 3 15 1.9027 3.6501 7.1368 1.4282 5.5551 6.7394 0.001\n"
    "GW 4 15 3.7877 -1.6128 7.2559 3.4663 -0.6626 10.6577 0.001\n"
    "GW 5 15 -3.7572 1.6557 7.4970 -5.4830 1.1258 9.1001 0.001\n"
    "GW 6 15 1.0407 -1.6147 8.9670 2.5946 -3.0747 6.4283 0.001\n"
    "GW 7 15 1.4624 2.5606 7.7143 1.5311 2.4219 11.4106 0.001\n"
    "GW 8 15 -0.8486 -0.1625 6.5853 -2.7531 1.0388 7.7836 0.001\n"
    "GE 0\nGN 0 0 0 0 13.0 -50.0\nEX 0 1 8 0 1 0\nFR 0 1 0 0 28.5 0\nXQ\nEN\n"
)


@pytest.mark.skipif(BASIS != "razor2p", reason="razor2p's feature")
def test_razor_pair_reuse_gate_does_not_count_a_declined_plan(tmp_path, monkeypatch):
    """The adversarial case for `test_razor_pair_reuse_runs_as_the_launcher`:
    with the reuse on, a deck whose plan is built and declines prints the
    launcher's bytes (it fills as off on both sides) and builds a plan, so a
    gate that counted plans built would pass it without the reuse having
    run. The reuse line counts that plan as declined, and the gate's proof
    (`_reuse_ran`) is false on it."""
    _no_reuse_vars(monkeypatch)
    name = "reuse_declines.nec"

    def prepare(d):
        (d / name).write_text(_DECLINING_DECK_1971, newline="")

    exe, ref, de, dl = _both(
        [name, "reuse.out"],
        tmp_path,
        prepare=prepare,
        env={"MOMWIRE_X_PAIR_REUSE": "1", "MW_EXE_TIMES": "1"},
    )
    assert exe.returncode == 0, exe.stderr
    _same(exe, ref, de, dl)
    built, declined, found = _reuse_counts(exe.stderr)
    assert built >= 1 and declined == built, (built, declined, found)
    assert not _reuse_ran(built, declined)
    # and the printout says so, with the census's reason, as the launcher's
    # does (`_same`, momwire#2186)
    note = (de / "reuse.out").read_bytes().split(b"\n")[2]
    assert note.startswith(b" momwire: pair_reuse not used - "), note


@pytest.mark.parametrize("deck", [DIPOLE], ids=lambda p: p.stem)
def test_razor_pair_reuse_unset_or_off_moves_no_byte(deck, tmp_path, monkeypatch):
    """Unset or off, either executable's printout is the launcher's, byte for
    byte, with no feature on line 2."""
    _no_reuse_vars(monkeypatch)

    def prepare(d):
        shutil.copy(deck, d / deck.name)

    offs = [None] + [{var: "0"} for var in _REUSE_VARS_1971]
    for i, env in enumerate(offs):
        run = tmp_path / str(i)
        run.mkdir()
        exe, ref, de, dl = _both(
            [deck.name, "reuse.out"], run, prepare=prepare, env=env
        )
        assert exe.returncode == 0, exe.stderr
        _same(exe, ref, de, dl)
        line2 = (de / "reuse.out").read_bytes().split(b"\n")[1]
        assert b"+" not in line2, line2


@pytest.mark.parametrize(
    "var",
    [
        "MOMWIRE_X_RAZOR_PAIR_REUSE",
        "MOMWIRE_X_OFFSET_REUSE",
        "MOMWIRE_X_CROSS_TRIPLE_REUSE",
    ],
)
def test_a_removed_reuse_variable_is_ignored_with_a_note(var, tmp_path, monkeypatch):
    """MOMWIRE_X_RAZOR_PAIR_REUSE and MOMWIRE_X_OFFSET_REUSE (removed in
    0.100.0) and MOMWIRE_X_CROSS_TRIPLE_REUSE (folded into pair_reuse before
    any release, momwire#2237), on every basis, are never read as a feature: set to 1 the
    executable answers the deck with no +pair_reuse on line 2 and says so on
    stderr in one line, before the deck is read, and so does any other
    non-blank value, "0" included; and a deck's card still turns the reuse on, the old variable deciding
    nothing."""
    from momwire import _features

    monkeypatch.delenv("MOMWIRE_X_PAIR_REUSE", raising=False)
    new, _since = _features.REMOVED_ENV[var]
    assert new == "MOMWIRE_X_PAIR_REUSE"
    note = _features.removed_env_note(var) + "\n"
    shutil.copy(DIPOLE, tmp_path / DIPOLE.name)
    (tmp_path / "card.nec").write_text(_PRAGMA + _REUSE_DECKS_1971["free"], newline="")

    def run(deck, value):
        out = tmp_path / "reuse.out"
        out.unlink(missing_ok=True)
        r = subprocess.run(
            [EXE, deck, out.name],
            cwd=tmp_path,
            env=dict(os.environ, **{var: value}),
            capture_output=True,
            text=True,
            check=False,
        )
        return r, out.read_bytes().split(b"\n")[1] if out.exists() else b""

    r, line2 = run(DIPOLE.name, "1")
    assert r.returncode == 0, r.stderr
    assert r.stderr == note
    assert b"pair_reuse" not in line2, line2
    r, line2 = run(DIPOLE.name, "0")
    assert r.returncode == 0 and r.stderr == note, r.stderr
    assert b"pair_reuse" not in line2, line2
    for value in ("1", "0"):
        r, line2 = run("card.nec", value)
        assert r.returncode == 0, r.stderr
        assert r.stderr == note
        assert line2.rstrip().endswith(b" +pair_reuse"), line2


# --- per-deck pragmas: `CM momwire: <name>` (`_features.deck_pragmas`) --------
#
# A deck's pragma card reads as the feature's variable set on, for that deck
# alone, through the same resolution the variable takes (`DeckPragmas` in
# standalone/momwire_razor2p.cpp): nec5-razor2p runs its part, nec5-bs2
# withholds the whole, and the variable at "0" beats the card. These
# executables carry pair_reuse only: a rotational_symmetry card is ignored,
# never refused, and named on line 2.

_PRAGMA = "CM momwire: pair_reuse\n"
_ROT_PRAGMA = "CM momwire: rotational_symmetry\n"
_ROT_NOTE = b" (pragma ignored: rotational_symmetry)"


@pytest.mark.skipif(BASIS != "razor2p", reason="razor2p's reuse")
@pytest.mark.parametrize("ground", sorted(_REUSE_DECKS_1971))
def test_the_pair_reuse_pragma_runs_as_the_launcher(ground, tmp_path, monkeypatch):
    """The card alone: the launcher's bytes, line 2 naming +pair_reuse on
    both, the reuse RUN (a plan built that did not decline), and every other
    byte the variable's. The variable at "0" beats it: no plan, no stamp,
    still the launcher's bytes."""
    _no_reuse_vars(monkeypatch)
    name = "pragma.nec"

    def prepare(d):
        (d / name).write_text(_PRAGMA + _REUSE_DECKS_1971[ground], newline="")

    lines = {}
    for state in (None, "1", "0"):
        run = tmp_path / str(state)
        run.mkdir()
        env = {"MW_EXE_TIMES": "1"}
        if state is not None:
            env["MOMWIRE_X_PAIR_REUSE"] = state
        exe, ref, de, dl = _both([name, "p.out"], run, prepare=prepare, env=env)
        assert exe.returncode == 0, exe.stderr
        _same(exe, ref, de, dl)
        built, declined, _found = _reuse_counts(exe.stderr)
        assert _reuse_ran(built, declined) == (state != "0"), (state, built, declined)
        lines[state] = (de / "p.out").read_bytes()
    assert lines[None] == lines["1"]
    assert lines[None].split(b"\n")[1].rstrip().endswith(b" +pair_reuse")
    assert b"+" not in lines["0"].split(b"\n")[1]


@pytest.mark.skipif(BASIS != "bs2", reason="nec5-bs2's reuse")
def test_nec5_bspline_runs_the_pair_reuse_pragma_as_the_variable(tmp_path, monkeypatch):
    """nec5-bs2 runs bs2's reuse (momwire#2063), so the card does what the
    variable does on this executable: a plan built, line 2 naming
    +pair_reuse, and the card's printout the variable's, byte for byte."""
    _no_reuse_vars(monkeypatch)
    deck = tmp_path / "pragma.nec"
    deck.write_text(_PRAGMA + _REUSE_DECKS_1971["free"], newline="")
    outs = {}
    for state in (None, "1"):
        env = dict(os.environ, MW_EXE_TIMES="1")
        if state is not None:
            env["MOMWIRE_X_PAIR_REUSE"] = state
        out = tmp_path / f"{state}.out"
        r = subprocess.run(
            [EXE, deck.name, out.name], cwd=tmp_path, env=env, capture_output=True
        )
        assert r.returncode == 0, r.stderr
        assert _reuse_counts(r.stderr)[0] >= 1, r.stderr
        outs[state] = out.read_bytes()
    assert b"NEC ERROR" not in outs[None]
    assert outs[None] == outs["1"]
    assert b"+pair_reuse" in outs[None].split(b"\n")[1]


@pytest.mark.parametrize(
    ("state", "note"),
    [
        (None, None),
        ("1", None),
        ("0", b" (pragma overridden: MOMWIRE_X_PAIR_REUSE=0)"),
        ("off", b" (pragma overridden: MOMWIRE_X_PAIR_REUSE=off)"),
        ("garbage", b" (pragma overridden: MOMWIRE_X_PAIR_REUSE=garbage)"),
    ],
)
@pytest.mark.parametrize("card", [True, False])
def test_a_card_the_variable_overrides_is_named_on_line_2(
    state, note, card, tmp_path, monkeypatch
):
    """momwire#2200: the variable decides, so a card it turned off did
    nothing and line 2 says which variable did it, as the launcher's does
    (the two printouts are byte for byte the same). A deck with no card gets
    no note."""
    _no_reuse_vars(monkeypatch)
    name = "over.nec"

    def prepare(d):
        head = _PRAGMA if card else "CM momwire- pair_reuse\n"
        (d / name).write_text(head + DIPOLE.read_text(encoding="latin-1"), newline="")

    env = {} if state is None else {"MOMWIRE_X_PAIR_REUSE": state}
    exe, ref, de, dl = _both([name, "p.out"], tmp_path, prepare=prepare, env=env)
    assert exe.returncode == 0, exe.stderr
    _same(exe, ref, de, dl)
    line2 = (de / "p.out").read_bytes().split(b"\n")[1].rstrip(b"\r")
    if card and note is not None:
        # The ladder cuts the note's names only when the whole line would not
        # fit, which depends on the variant name (macOS's "legacy" is longer
        # than "avx2").
        from momwire.dropin.nec5._printout import _STAMP_COLUMNS

        cut = b" (pragma overridden)"
        if line2.endswith(cut):
            assert len(line2) - len(cut) + len(note) > _STAMP_COLUMNS, line2
        else:
            assert line2.endswith(note), line2
    else:
        assert b"pragma" not in line2, line2


def test_a_rotational_symmetry_pragma_is_ignored_not_refused(tmp_path, monkeypatch):
    """The executables carry no rotational symmetry (the drop-ins' alone),
    so its card is ignored: exit 0, a printout, and line 2 says so; every
    other byte is the deck's with the card spelled as prose."""
    _no_reuse_vars(monkeypatch)
    monkeypatch.delenv("MOMWIRE_X_ROTATIONAL_SYMMETRY", raising=False)
    body = DIPOLE.read_text(encoding="latin-1")
    outs = {}
    for key, head in (
        ("card", _ROT_PRAGMA),
        ("prose", "CM momwire- rotational_symmetry\n"),
    ):
        deck = tmp_path / f"{key}.nec"
        deck.write_text(head + body, encoding="latin-1", newline="")
        out = tmp_path / f"{key}.out"
        r = subprocess.run(
            [EXE, deck.name, out.name], cwd=tmp_path, capture_output=True, check=False
        )
        assert r.returncode == 0 and r.stderr == b"", r
        outs[key] = out.read_bytes().split(b"\n")
    card, prose = outs["card"], outs["prose"]
    assert card[1].rstrip(b"\r") == prose[1].rstrip(b"\r") + _ROT_NOTE
    assert [x.replace(b"momwire:", b"momwire-") for x in card[2:]] == prose[2:]


# The reader's table (tests/test_deck_pragma.py) through both programs: every
# name is one this build does not take, so line 2's "(pragma ignored: ...)"
# shows exactly what each reader found, in order.
_READER_CASES = (
    "CM momwire: zq\n",
    "cm MOMWIRE: Zq\n",
    "  \tCM \t momwire:\t  zq tail\n",
    "CM \tmomwire: zq\n",
    "CMmomwire:zq\n",
    "CM momwire: zq,zr\n",
    "CM momwire: zq-x\n",
    "CM momwire: 42x\n",
    "CM momwire:\n",
    "CM momwire: ??? zq\n",
    "CM uses momwire: zq\n",
    "CM momwire : zq\n",
    "CE momwire: zq\n",
    "CM momwire: zq\nCM momwire: zr\nCM momwire: ZQ\n",
    "CM a\r\nCM momwire: zq\r\n",
    "CM momwire: zq\xe9x\n",
    "CM momwire: \xb2zq\n",
)


@pytest.mark.parametrize("cards", _READER_CASES)
def test_the_pragma_reader_is_pythons(cards, tmp_path):
    from momwire import _features

    name = "reader.nec"

    def prepare(d):
        body = DIPOLE.read_bytes().decode("latin-1")
        (d / name).write_bytes((cards + body).encode("latin-1"))

    exe, ref, de, dl = _both([name, "r.out"], tmp_path, prepare=prepare)
    assert exe.returncode == 0, exe.stderr
    _same(exe, ref, de, dl)
    line2 = (de / "r.out").read_bytes().split(b"\n")[1].rstrip(b"\r").decode("latin-1")
    found = _features.deck_pragmas(cards)
    if found:
        assert line2.endswith(f" (pragma ignored: {', '.join(found)})"), line2
    else:
        assert "pragma" not in line2, line2


# Line 2 past its 79 columns (momwire#2158): the note's names go first, then
# the note, and the basis name stays. Ten ignored names, one card each, overflow
# with the names and fit as "(pragma ignored)"; one name of a hundred and
# twenty characters is cut the same way, since the note's short form fits.
_OVERLONG_CASES = (
    "".join(f"CM momwire: zq{i:02d}\n" for i in range(10)),
    "CM momwire: " + "z" * 120 + "\n",
)


@pytest.mark.parametrize("cards", _OVERLONG_CASES, ids=["ten-names", "one-long-name"])
def test_an_overlong_line_2_is_cut_as_pythons(cards, tmp_path):
    name = "long.nec"

    def prepare(d):
        body = DIPOLE.read_bytes().decode("latin-1")
        (d / name).write_bytes((cards + body).encode("latin-1"))

    exe, ref, de, dl = _both([name, "r.out"], tmp_path, prepare=prepare)
    assert exe.returncode == 0, exe.stderr
    _same(exe, ref, de, dl)
    line2 = (de / "r.out").read_bytes().split(b"\n")[1].rstrip(b"\r").decode("latin-1")
    assert len(line2) <= 79, line2
    assert f" {BASIS} " in line2, line2
    assert line2.endswith(" (pragma ignored)"), line2


@pytest.mark.skipif(BASIS != "razor2p", reason="razor2p's reuse")
def test_the_pragma_is_per_structure_in_a_stream(tmp_path, monkeypatch):
    """SimNEC's `- -`, one process: a structure with the card, one without,
    one with again. Each printout is the launcher's, line 2 naming the
    reuse on the first and third only, and the plans built are the two
    structures that asked."""
    _no_reuse_vars(monkeypatch)
    body = _REUSE_DECKS_1971["free"].replace("EN\n", "NX\n")
    stream = (_PRAGMA + body + body + _PRAGMA + body).encode("latin-1")
    runs = []
    for name, prog in (("exe", EXE), ("launcher", _launcher())):
        d = tmp_path / name
        d.mkdir()
        runs.append(
            subprocess.run(
                [prog, "-", "-"],
                cwd=d,
                input=stream,
                env=dict(os.environ, MW_EXE_TIMES="1"),
                capture_output=True,
                check=False,
            )
        )
    exe, ref = runs
    assert (
        (exe.returncode, exe.stdout) == (ref.returncode, ref.stdout) == (0, ref.stdout)
    )
    # MW_EXE_TIMES's reuse line after each structure (process totals)
    totals = [
        (int(m[1]) - int(m[2]), int(m[3]))
        for m in _REUSE_LINE.finditer(exe.stderr.decode("latin-1"))
    ]
    assert len(totals) == 3, exe.stderr
    ran = [b != a for a, b in zip([(0, 0), *totals], totals, strict=False)]
    assert ran == [True, False, True], totals
    stamps = [
        b" +pair_reuse" in line
        for line in exe.stdout.split(b"\n")
        if line.startswith(b" momwire ")
    ]
    assert stamps == [True, False, True], stamps


# --- one bound across every build's store (momwire#2014) ----------------------

_MB = 1 << 20
# Served by every build here, and it keeps its Sommerfeld masters in the store.
STORE_DECK = FIXTURES / "razor_printout_somm" / "gn0_served_dipole.nec"


def _store_files(root):
    return {p.name: p.stat().st_size for p in (root / "exe").glob("*/*.grid")}


def _store_total(root):
    return sum(
        p.stat().st_size for p in (root / "exe").glob("*/*") if p.suffix != ".tmp"
    )


def _seed_old_builds(root, builds=6, tables=2):
    """Replaced builds' tables, 1 MB each, the oldest first in LRU order."""
    now = time.time()
    seeded = []
    for b in range(builds):
        d = root / "exe" / f"0.1.0-replaced-{b}"
        d.mkdir(parents=True)
        for t in range(tables):
            p = d / f"master-{t:016x}.grid"
            p.write_bytes(b"\0" * _MB)
            then = now - 86400.0 * (10 + builds - b)
            os.utime(p, (then, then))
            seeded.append(p)
    return seeded


def _store_run(tmp_path, name, env):
    out = tmp_path / f"{name}.out"
    r = subprocess.run(
        [EXE, str(STORE_DECK), str(out)],
        cwd=tmp_path,
        env=dict(env, MOMWIRE_BELOW_ANCHORS="off"),
        capture_output=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    return out.read_bytes()


def _store_reference(tmp_path):
    """The deck's printout with no store, and the size of the tables it keeps."""
    solo = tmp_path / "solo"
    env = dict(os.environ, MOMWIRE_SOMM_CACHE_DIR=str(solo), MOMWIRE_SOMM_CACHE="1")
    env.pop("MOMWIRE_SOMM_CACHE_MAX_MB", None)
    want = _store_run(tmp_path, "nostore", dict(env, MOMWIRE_SOMM_CACHE="0"))
    assert _store_run(tmp_path, "solo", env) == want
    files = _store_files(solo)
    assert files, "the deck kept no table: nothing here would run the eviction"
    return want, files, sum(files.values())


def test_the_store_bound_spans_every_build(tmp_path):
    """Replaced builds' directories count against MOMWIRE_SOMM_CACHE_MAX_MB: a
    run evicts their tables, oldest first, keeps every table of its own, and
    answers the same bytes cold and warm."""
    want, own, own_size = _store_reference(tmp_path)
    limit = own_size // _MB + 3
    store = tmp_path / "store"
    seeded = _seed_old_builds(store)
    assert _store_total(store) > limit * _MB
    env = dict(
        os.environ,
        MOMWIRE_SOMM_CACHE_DIR=str(store),
        MOMWIRE_SOMM_CACHE="1",
        MOMWIRE_SOMM_CACHE_MAX_MB=str(limit),
    )
    assert _store_run(tmp_path, "cold", env) == want
    assert _store_total(store) <= limit * _MB
    left = [p.exists() for p in seeded]
    assert not all(left), "nothing was evicted"
    assert left == sorted(left), "evicted out of LRU order"
    assert set(own) <= set(_store_files(store))
    kept = sorted((store / "exe").glob("*/*.grid"))
    assert _store_run(tmp_path, "warm", env) == want
    assert _store_total(store) <= limit * _MB
    assert all(p.exists() for p in kept), "a warm run evicted a table"


def test_the_store_bound_holds_at_the_platform_default_directory(tmp_path):
    """No MOMWIRE_SOMM_CACHE_DIR: the bound walks the platform's own cache
    directory, under a private home so no real store is touched."""
    want, _own, own_size = _store_reference(tmp_path)
    home = tmp_path / "home"
    if sys.platform == "win32":
        root = home / "AppData" / "Local" / "momwire" / "Cache" / "sommerfeld"
    elif sys.platform == "darwin":
        root = home / "Library" / "Caches" / "momwire" / "sommerfeld"
    else:
        root = home / ".cache" / "momwire" / "sommerfeld"
    seeded = _seed_old_builds(root)
    env = dict(
        os.environ,
        HOME=str(home),
        USERPROFILE=str(home),
        LOCALAPPDATA=str(home / "AppData" / "Local"),
        XDG_CACHE_HOME=str(home / ".cache"),
        MOMWIRE_SOMM_CACHE="1",
        MOMWIRE_SOMM_CACHE_MAX_MB=str(own_size // _MB + 3),
    )
    env.pop("MOMWIRE_SOMM_CACHE_DIR", None)
    assert _store_run(tmp_path, "default-dir", env) == want
    assert not all(p.exists() for p in seeded), "nothing was evicted"
    assert _store_total(root) <= (own_size // _MB + 3) * _MB


def test_a_table_open_in_another_process_is_skipped_not_an_error(tmp_path):
    """Another build holds its oldest table open while this run evicts: Windows
    refuses the delete and POSIX lets the holder keep reading. Either way the
    run succeeds with the same bytes and the holder's read comes back whole."""
    want, _own, own_size = _store_reference(tmp_path)
    store = tmp_path / "store"
    seeded = _seed_old_builds(store)
    env = dict(
        os.environ,
        MOMWIRE_SOMM_CACHE_DIR=str(store),
        MOMWIRE_SOMM_CACHE="1",
        MOMWIRE_SOMM_CACHE_MAX_MB=str(own_size // _MB + 3),
    )
    with open(seeded[0], "rb") as held:
        assert _store_run(tmp_path, "held", env) == want
        assert len(held.read()) == _MB
        if sys.platform == "win32":
            assert seeded[0].exists()
    assert not seeded[1].exists(), "the next-oldest table was not evicted"


# --- momwire#1847: the transmitted anchors (reach 1: the executables refuse it) ---


def test_transmitted_anchors_is_refused_by_name(tmp_path, monkeypatch):
    """The C++ route carries the anchored grid (bs2's buried fill and the
    sinusoidal lane read it when requested), but its reach is the hosted app
    (level 1), so no executable carries it in EXE_FEATURES: asked on, every
    executable refuses it in the registry's sentence before reading the deck,
    and writes nothing."""
    from momwire import _features

    monkeypatch.delenv("MOMWIRE_X_TRANSMITTED_ANCHORS", raising=False)
    shutil.copy(MIXED, tmp_path / MIXED.name)
    r = subprocess.run(
        [EXE, MIXED.name, "anchors.out"],
        cwd=tmp_path,
        env=dict(os.environ, MOMWIRE_X_TRANSMITTED_ANCHORS="1"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert r.stderr == _features.EXE_REFUSAL.format(name="transmitted_anchors") + "\n"
    assert not (tmp_path / "anchors.out").exists()


# --- momwire#1898: kcl_nullspace (reach 9, on by default since 2026-11-28) -------
#
# bs2's port solve (`bspline::solve_ports`) eliminates the junction rows before
# the factor unless MOMWIRE_X_KCL_NULLSPACE is set off; razor2p's route has no
# junction rows to eliminate and takes the variable unread (`EXE_IGNORED`), as
# Python's razor2p does. MW_EXE_TIMES's kcl line counts the routes the port
# solves took, so these tests can tell the reduction ran rather than infer it.

_KCL = "MOMWIRE_X_KCL_NULLSPACE"
_KCL_ROUTES = re.compile(rb"^cxx: kcl routes reduced (\d+), schur (\d+)\r?$", re.M)


def _kcl_deck() -> str:
    """A fed dipole with a three-wire node at its top and a two-wire bend at
    its foot: junction rows of three and two entries, both signs."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_kcl_nullspace_cxx_1898 import THREE_WIRE_NODE

    return THREE_WIRE_NODE


def _kcl_routes(stderr: bytes) -> tuple[int, int]:
    m = _KCL_ROUTES.search(stderr)
    assert m, stderr
    return int(m[1]), int(m[2])


@pytest.mark.reach(9)
@pytest.mark.parametrize("state", [None, "0", "1"], ids=["default", "off", "on"])
def test_kcl_nullspace_answers_as_the_launcher(state, tmp_path, monkeypatch):
    """At its default, set off and set on: the executable's printout is the
    launcher's under the fixture gates' platform rule, line 2 never names it
    (default-on), and on bs2 the reduction runs exactly when it is not set
    off, one reduced solve and no Schur fallback; on razor2p never."""
    monkeypatch.delenv(_KCL, raising=False)
    deck = _kcl_deck()

    def prepare(d):
        (d / "kcl.nec").write_text(deck, newline="")

    env = {"MW_EXE_TIMES": "1", **({} if state is None else {_KCL: state})}
    exe, ref, de, dl = _both(["kcl.nec", "kcl.out"], tmp_path, prepare=prepare, env=env)
    assert exe.returncode == 0, exe.stderr
    _same_by_platform(exe, ref, de, dl)
    line2 = (de / "kcl.out").read_bytes().split(b"\n")[1]
    assert b"kcl_nullspace" not in line2, line2
    runs = BASIS == "bs2" and state != "0"
    assert _kcl_routes(exe.stderr) == ((1, 0) if runs else (0, 0)), exe.stderr


@pytest.mark.reach(9)
def test_kcl_nullspace_moves_the_executables_solve_within_its_drift(
    tmp_path, monkeypatch
):
    """The executable's own solve at full precision (MW_EXE_ARRAYS), default
    against MOMWIRE_X_KCL_NULLSPACE=0: on bs2 the bits move (the reduction is
    other arithmetic, so a default that did not run it would read equal) and
    by no more than the registry's drift; on razor2p not a bit."""
    from momwire import _features

    monkeypatch.delenv(_KCL, raising=False)
    deck = _kcl_deck()
    got = {}
    for state in (None, "0"):
        d = tmp_path / ("default" if state is None else "off")
        arrays = d / "arrays"
        arrays.mkdir(parents=True)
        (d / "kcl.nec").write_text(deck, newline="")
        env = dict(os.environ, MW_EXE_ARRAYS=str(arrays))
        if state is not None:
            env[_KCL] = state
        r = subprocess.run(
            [EXE, "kcl.nec", "kcl.out"],
            cwd=d,
            env=env,
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        got[state] = {
            p.name: np.fromfile(p, dtype=np.complex128)
            for p in sorted(arrays.glob("*.bin"))
            if p.name.endswith(("_y.bin", "_coeffs.bin"))
        }
    on, off = got[None], got["0"]
    assert sorted(on) == sorted(off) and on, (sorted(on), sorted(off))
    if BASIS != "bs2":
        for name in on:
            assert on[name].tobytes() == off[name].tobytes(), name
        return
    assert any(on[n].tobytes() != off[n].tobytes() for n in on)
    drift = _features.FEATURES["kcl_nullspace"].drift
    for name in on:
        rel = np.max(np.abs(on[name] - off[name])) / np.max(np.abs(off[name]))
        assert rel <= drift, (name, rel, drift)


# --- momwire#2407: feed_break (reach 9 since 2026-12-21, off by default) --------
#
# nec5-bs2 runs MOMWIRE_X_FEED_BREAK=1 as its launcher does (EXE_FEATURES),
# with no "uncertified" note at any level it reaches. On the NEC-5 dialect
# the break never acts (the seam already cuts a knot feed into a node gap),
# and line 2 names the feature only where it acts (momwire#2407, 12-23), so
# the printout is the flag-off one byte for byte, line 2 included.
# nec5-razor2p takes the variable and ignores it (EXE_IGNORED), as Python's
# razor2p does: line 2 names nothing and the bytes are the off ones. The
# decks are the invented ones of tests/data/feed_break_2407.

_FEED_BREAK = "MOMWIRE_X_FEED_BREAK"
_FEED_BREAK_DECKS = sorted((ROOT / "tests" / "data" / "feed_break_2407").glob("*.nec"))


@pytest.mark.reach(9)
@pytest.mark.parametrize("deck", _FEED_BREAK_DECKS, ids=lambda p: p.stem)
def test_feed_break_answers_as_the_launcher(deck, tmp_path, monkeypatch):
    """Set on: the executable's printout is the launcher's under the fixture
    gates' platform rule, and line 2 names it on neither bs2 (where it acts
    nowhere on this dialect) nor razor2p, never uncertified."""
    monkeypatch.delenv(_FEED_BREAK, raising=False)

    def prepare(d):
        shutil.copy(deck, d / deck.name)

    env = {_FEED_BREAK: "1", "MOMWIRE_BELOW_ANCHORS": "off"}
    exe, ref, de, dl = _both([deck.name, "fb.out"], tmp_path, prepare=prepare, env=env)
    assert exe.returncode == 0, exe.stderr
    _same_by_platform(exe, ref, de, dl)
    line2 = (de / "fb.out").read_bytes().split(b"\n")[1]
    assert b"uncertified" not in line2, line2
    assert b"feed_break" not in line2, line2


@pytest.mark.reach(9)
@pytest.mark.parametrize("deck", _FEED_BREAK_DECKS, ids=lambda p: p.stem)
def test_feed_break_moves_only_line_2_on_the_nec5_dialect(deck, tmp_path, monkeypatch):
    """The executable on against off, every byte: nothing moves, on bs2
    (the NEC-5 seam's node gap is already the broken basis, so the break
    acts nowhere and line 2 does not name it) or on razor2p, which ignores
    the variable."""
    monkeypatch.delenv(_FEED_BREAK, raising=False)
    got = {}
    for state in ("0", "1"):
        out = tmp_path / f"{state}.out"
        r = subprocess.run(
            [EXE, str(deck), str(out)],
            env=dict(
                os.environ, **{_FEED_BREAK: state, "MOMWIRE_BELOW_ANCHORS": "off"}
            ),
            capture_output=True,
            check=False,
        )
        assert (r.returncode, r.stdout) == (0, b""), r
        got[state] = out.read_bytes().split(b"\n")
    off, on = got["0"], got["1"]
    assert on == off


# --- momwire#2494 / #2497: bend_exact_kernel (reach 9 since 2026-12-26, on by
# default since 2026-12-27) ----------------------------------------------------
#
# nec5-bs2 and nec5-razor2p both run it with MOMWIRE_X_BEND_EXACT_KERNEL
# unset, as their launchers do (EXE_FEATURES; both families honour it, so
# neither ignores it): the printout is the launcher's under the fixture
# gates' platform rule (bytes on Linux, PRINTOUT_RTOL_WIN32 / _MACOS
# elsewhere), line 2 names neither the feature nor "uncertified" at any
# level it reaches, and "1" is the default's printout. The
# decks are the invented ones of tests/data/bend_exact_kernel_exe_2494 (bs2's
# executable decks) and tests/data/razor_bend_exact_kernel_exe_2494
# (razor2p's), each run on both bases. On a buried deck both routes step
# aside, as Python's do, so the default against "0" moves nothing; on every
# other deck the answer moves, so the gate cannot pass with the route absent.

_BEND = "MOMWIRE_X_BEND_EXACT_KERNEL"
_BEND_DECKS = sorted(
    p
    for d in ("bend_exact_kernel_exe_2494", "razor_bend_exact_kernel_exe_2494")
    for p in (ROOT / "tests" / "data" / d).glob("*.nec")
)

# the time lines, which a printout's on and off runs differ in
_TIMED = re.compile(rb"^( {24}FILL=| RUN TIME =)")


def _bend_id(p: Path) -> str:
    return f"{p.parent.name.split('_')[0]}-{p.stem}"


def _has_buried_wire(deck: Path) -> bool:
    """A GW card with an end below z = 0 (these decks' ground plane)."""
    for line in deck.read_text(encoding="latin-1").splitlines():
        f = [x for x in re.split(r"[,\s]+", line.strip()) if x]
        if f and f[0] == "GW" and len(f) >= 9:
            if float(f[5]) < 0.0 or float(f[8]) < 0.0:
                return True
    return False


@pytest.mark.reach(9)
@pytest.mark.parametrize("deck", _BEND_DECKS, ids=_bend_id)
def test_bend_exact_kernel_answers_as_the_launcher(deck, tmp_path, monkeypatch):
    """Unset (on by default): the executable's printout is the launcher's
    under the fixture gates' platform rule, and line 2 names neither it nor
    an "uncertified" note."""
    monkeypatch.delenv(_BEND, raising=False)

    def prepare(d):
        shutil.copy(deck, d / deck.name)

    env = {"MOMWIRE_BELOW_ANCHORS": "off"}
    exe, ref, de, dl = _both(
        [deck.name, "bend.out"], tmp_path, prepare=prepare, env=env
    )
    assert exe.returncode == 0, exe.stderr
    _same_by_platform(exe, ref, de, dl)
    line2 = (de / "bend.out").read_bytes().split(b"\n")[1].rstrip(b"\r")
    assert b"uncertified" not in line2, line2
    assert b"bend_exact_kernel" not in line2, line2


@pytest.mark.reach(9)
@pytest.mark.parametrize("deck", _BEND_DECKS, ids=_bend_id)
def test_bend_exact_kernel_moves_the_answer_where_python_acts(
    deck, tmp_path, monkeypatch
):
    """The executable unset (on by default) against "0", every byte: line 2
    is the same; the rest moves on every deck but the buried ones bs2 steps
    aside on (all of them; Python's route does too) and bs2's own buried
    deck, whose segments are too long for the exact kernel on either
    family. razor2p corrects a buried bend in each medium's own fill on both
    routes (the #2498 follow-up), so its buried decks move. "1" is the unset
    printout."""
    monkeypatch.delenv(_BEND, raising=False)
    got = {}
    for state in ("0", "1", None):
        out = tmp_path / f"{state}.out"
        env = dict(os.environ, MOMWIRE_BELOW_ANCHORS="off")
        if state is not None:
            env[_BEND] = state
        r = subprocess.run(
            [EXE, str(deck), str(out)], env=env, capture_output=True, check=False
        )
        assert (r.returncode, r.stdout) == (0, b""), r
        got[state] = out.read_bytes().split(b"\n")
    off, on = got["0"], got[None]
    assert on[1] == off[1]
    assert [ln for ln in got["1"] if not _TIMED.match(ln)] == [
        ln for ln in on if not _TIMED.match(ln)
    ]
    body_on = [ln for i, ln in enumerate(on) if i != 1 and not _TIMED.match(ln)]
    body_off = [ln for i, ln in enumerate(off) if i != 1 and not _TIMED.match(ln)]
    if _has_buried_wire(deck) and (
        BASIS == "bs2" or deck.parent.name.startswith("bend_")
    ):
        assert body_on == body_off
    else:
        assert body_on != body_off
