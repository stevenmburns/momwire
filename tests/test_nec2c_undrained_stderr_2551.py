"""Bare stdin never hangs a host that does not read stderr (momwire#2551).

SimNEC keeps one NEC-2 engine for a session, writes its decks to that
engine's stdin and never reads its stderr. A pipe holds a few KB (4096 bytes
here, a size hosts are known to use): once the advisories a session raises
have filled it, the engine blocks on the write and the host waits forever for
a printout. So this form follows MOMWIRE_ADVISORIES as every other does:
nothing unless asked, and then at most ``ADVISORIES_CAP`` bytes a process.

Twelve invented thick dipoles, each a different length, so that each one's
`PointGapConvention` text is its own and no once-per-text rule can hide it:
about 1 KB apiece, 11 KB in all. The pipe is not read until the engine has
exited. Launchers (every way the portal answers bare stdin) and the no-Python
executable, where a variable names one.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import momwire_serve_client as mech
import pytest

fcntl = pytest.importorskip("fcntl", reason="no POSIX pipes to size on Windows")

F_SETPIPE_SZ = getattr(fcntl, "F_SETPIPE_SZ", 1031)
pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="F_SETPIPE_SZ, a pipe of a chosen size, is Linux's"
)

EXE = os.environ.get("MOMWIRE_NEC2C_SIN_STANDALONE_EXE")
PIPE = 4096
DECKS = 12
# The whole session takes a second or two; a hang costs this once. Wide for a
# loaded runner's cold start.
TIMEOUT = 90
MODES = [None, "deck", "all"]
_FILL = re.compile(rb"FILL: +\d+ msec  FACTOR: +\d+ msec|RUN TIME = +[0-9.]+")
_DIVIDER = mech.ADVISORIES_DIVIDER_HEAD.encode()


def _dipole(k: int, comment: str = "invented (momwire#2551)") -> str:
    half = 0.25 + 0.002 * k
    return (
        f"CM {comment}\nCE\nGW 1 21 0 0 {-half} 0 0 {half} .01\nGE 0\n"
        "FR 0 1 0 0 300.\nEX 0 1 11 0 1. 0.\nXQ\nNX\n"
    )


SESSION = "".join(_dipole(k) for k in range(DECKS)).encode()


def _undrained(prog, session: bytes, mode, tmp_path) -> tuple[bytes, bytes]:
    """(stdout, stderr) of one bare-stdin session whose stderr is a full-size
    unread pipe until the engine has exited."""
    env = dict(os.environ, MOMWIRE_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env["MOMWIRE_PORTAL_RUNTIME_DIR"] = str(tmp_path)
    env.pop(mech.ADVISORIES_ENV, None)
    if mode is not None:
        env[mech.ADVISORIES_ENV] = mode
    read, write = os.pipe()
    try:
        try:
            assert fcntl.fcntl(write, F_SETPIPE_SZ, PIPE) == PIPE
            proc = subprocess.Popen(
                [prog],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=write,
                env=env,
            )
        finally:
            os.close(write)
        try:
            out, _ = proc.communicate(session, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
            waiting = os.read(read, PIPE)
            pytest.fail(
                f"{Path(prog).name} hung with {len(waiting)} bytes of stderr unread, "
                f"{out.count(b'ANTENNA INPUT PARAMETERS')} decks answered: "
                f"{waiting[:200]!r}"
            )
        # The engine has exited; a shared server it left holds no end of it.
        os.set_blocking(read, False)
        try:
            err = os.read(read, 2 * PIPE)
        except BlockingIOError:
            err = b""
        assert proc.returncode == 0
        return out, err
    finally:
        os.close(read)


def _launcher(name: str) -> str:
    path = shutil.which(name) or str(Path(sys.executable).parent / name)
    if not Path(path).exists():
        pytest.skip(f"{name} is not installed beside this interpreter")
    return path


def _engine(name: str) -> str:
    return EXE if name == "executable" else _launcher(name)


_INTEGRATION = pytest.mark.integration
ENGINES = [
    # one launcher in the PR lane; the rest where the other subprocess tests run
    pytest.param("momwire-nec2c-sinusoidal"),
    pytest.param("momwire-nec2c-bs2", marks=_INTEGRATION),
    pytest.param("momwire-nec2c-sg", marks=_INTEGRATION),
    # raises an advisory of its own as well, at every structure
    pytest.param("momwire-nec2c-arrayblock", marks=_INTEGRATION),
    pytest.param("momwire-nec2d", marks=_INTEGRATION),
    pytest.param(
        "executable",
        marks=pytest.mark.skipif(
            not EXE,
            reason="MOMWIRE_NEC2C_SIN_STANDALONE_EXE names no built executable",
        ),
    ),
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ENGINES)
def test_a_session_is_answered_whole(name, mode, tmp_path):
    out, err = _undrained(_engine(name), SESSION, mode, tmp_path)
    assert out.count(b"ANTENNA INPUT PARAMETERS") == DECKS
    assert b"PointGapConvention" not in out
    if mode is None:
        assert err == b""
        return
    note = mech.ADVISORIES_CAPPED.encode()
    assert err.startswith(_DIVIDER + b"structure 1 of the stream\n")
    assert b"\nPointGapConvention: point-gap feed on thick wire: " in err
    assert err.endswith(note) and err.count(note) == 1
    assert len(err) <= mech.ADVISORIES_CAP + len(note)


@pytest.mark.integration
@pytest.mark.parametrize("mode", MODES)
def test_the_shared_launcher_answers_and_says_nothing(mode, tmp_path):
    """Its solves' advisories go to the server's log, in every mode."""
    prog = _launcher("momwire-nec2c-shared")
    out, err = _undrained(prog, SESSION, mode, tmp_path)
    assert out.count(b"ANTENNA INPUT PARAMETERS") == DECKS
    assert err == b""


@pytest.mark.parametrize("name", [ENGINES[0], ENGINES[-1]])
def test_the_printout_and_the_reduced_field_line_do_not_follow_the_mode(name, tmp_path):
    """`CM FF`'s own stderr line is the deck's, not an advisory: written in
    every mode, and the printout is the same bytes."""
    session = (_dipole(0, "FF 2") + _dipole(1)).encode()
    runs = [_undrained(_engine(name), session, mode, tmp_path) for mode in MODES]
    assert runs[0][1] == b"reducedField:2\n"
    printouts = {_FILL.sub(b"<t>", out) for out, _err in runs}
    assert len(printouts) == 1
    for _out, err in runs[1:]:
        lines = err.splitlines(keepends=True)
        assert lines.count(b"reducedField:2\n") == 1
        assert sum(ln.startswith(b"PointGapConvention: ") for ln in lines) == 2
