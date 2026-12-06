"""The shared engine: one thin client per spawn, one resident server (#379).

``momwire-nec2c-shared`` exists for one measured reason — SimNEC spawns a
fresh engine per evaluation burst and throws it away, so every burst pays the
cold start and the cross-deck cache never survives to be hit. Splitting the
process is only worth anything if three things hold, and each of them is a
test here rather than a claim:

* **the answer does not change.** Every fixture deck streamed through
  client→server is the stock engine's printout, byte for byte, wall-clock
  timings aside (the one non-deterministic field, canonicalised by the same
  ``scripts/nec_portal_capture.py`` helper the fixtures were captured with).
  Including the three refusal decks: an ``ERROR:`` printout is part of the
  contract and travels the socket like any other.
* **the client is thin.** It imports neither momwire nor NumPy — the whole
  saving is that import not happening — and answers ``-version`` from
  distribution metadata without spawning anything.
* **the cache outlives the client.** A deck solved by one invocation is
  served from cache to the NEXT invocation, which is the case the issue is
  about and the one a per-burst process can never reach.

The rest is the failure modes a resident server has and a per-burst process
does not: a crew firing 16 clients at a directory with no server in it, a
client killed mid-solve, and a server nobody comes back to.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import tomllib

import momwire_nec2c_client as client
from momwire.dropin.nec2c import _portal as nec_portal
from momwire.dropin.nec2c import main as portal_main

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "nec_portal"
ALL_NAMES = tuple(sorted(p.stem for p in FIXTURE_DIR.glob("*.deck")))
# The corpus decks whose answer is a REFUSAL, which travels the socket like
# any other answer and is gated by the same byte oracle. There are none: this
# list is the shape the gate below needs, kept empty rather than deleted.
#
# The three hand-authored network probes were here from #930 until
# momwire#456 phase C and they SOLVE now, alongside the four decks that unit
# added (`dipole_tl_zero_length`, `dipole_nt_all_zero`,
# `dipole_ld_nt_colocated`, `dipole_ex6_gyrator`). The four MININEC-ground
# decks joined them for #458 and left again with momwire#487, which measured
# the oracle answering the idiom as plain perfect ground and retired the
# refusal (`docs/design/mininec-ground-idiom.md`).
REFUSED_NAMES: tuple[str, ...] = ()

NX_ECHO = re.compile(r"^\s*DATA CARD No:\s+\d+ NX\b", re.MULTILINE)
LISTENING = re.compile(r"^\S+ listening pid=(\d+) socket=(\S+)$", re.MULTILINE)

CLIENT_ARGV = [sys.executable, "-m", "momwire_nec2c_client"]


def _load_capture_module():
    """The capture script's timing canonicaliser — scripts/ is not a package."""
    path = REPO_ROOT / "scripts" / "nec_portal_capture.py"
    spec = importlib.util.spec_from_file_location("nec_portal_capture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAPTURE = _load_capture_module()


def fixture_deck(name: str) -> str:
    """A fixture deck verbatim. All 45 already carry their ``NX`` terminator,
    so appending one would frame a second, EMPTY deck — legal, and a silent way
    to double every count a test makes about how many decks were solved."""
    return (FIXTURE_DIR / f"{name}.deck").read_text()


def deck_body(name: str) -> str:
    """The deck with its terminator taken off — an unterminated body."""
    return re.sub(r"(?im)^\s*NX\b.*\n?\Z", "", fixture_deck(name))


def deck_ending_in_en(name: str) -> str:
    """The deck a standalone ``.nec`` file is: ``EN`` where ``NX`` was."""
    return f"{deck_body(name)}EN\n"


# --------------------------------------------------------------------------
# harness
# --------------------------------------------------------------------------


@pytest.fixture
def runtime():
    """A private runtime directory, and every server started in it reaped.

    Not ``tmp_path``: the socket name has to fit in ``sun_path``'s 107 bytes,
    and pytest's directory names are long enough (and the box's ``TMPDIR``
    unpredictable enough) that a test would fail for a reason having nothing
    to do with what it tests. A short ``mkdtemp`` prefix keeps the whole
    budget under 40 bytes.

    Teardown SIGTERMs by pid rather than by name so a developer's own resident
    server — the one this feature exists to leave running — is never killed by
    running the tests.
    """
    room = tempfile.mkdtemp(prefix="mw379-")
    try:
        yield room
    finally:
        for pid in server_pids(room):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and any(
            _alive(pid) for pid in server_pids(room)
        ):
            time.sleep(0.05)
        shutil.rmtree(room, ignore_errors=True)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def logs(room: str) -> str:
    return "".join(
        (Path(room) / name).read_text(errors="replace")
        for name in sorted(os.listdir(room))
        if name.endswith(".log")
    )


def server_pids(room: str) -> list[int]:
    """Every server that got as far as binding a socket in ``room``."""
    return [int(pid) for pid, _path in LISTENING.findall(logs(room))]


def sockets(room: str) -> list[str]:
    return sorted(n for n in os.listdir(room) if n.endswith(".sock"))


def run_client(
    room: str,
    decks: str = "",
    *args: str,
    timeout: float = 300.0,
    env: dict[str, str] | None = None,
    argv: list[str] | None = None,
):
    """One client run. ``env`` overlays the inherited environment (a ``None``
    value unsets a name), and ``argv`` replaces the command — the two knobs the
    momwire#628 gates need, since the bug was about basis sources that are
    neither flags nor decks."""
    room_env = {**os.environ, "MOMWIRE_PORTAL_RUNTIME_DIR": room}
    for name, value in (env or {}).items():
        if value is None:
            room_env.pop(name, None)
        else:
            room_env[name] = value
    return subprocess.run(
        [*(argv or CLIENT_ARGV), *args],
        input=decks,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=room_env,
    )


def stock(decks: str, argv: list[str] | None = None) -> str:
    """What a FRESH stock ``momwire-nec2c`` process answers to ``decks``.

    In-process rather than spawned: ``main`` takes its streams, and
    ``configure_engine`` resets the basis and the cache on entry, so one call
    is indistinguishable from one process — which is the whole reason the
    oracle can afford to be all 45 decks. Inside `engine_scope`, because the
    reset is on ENTRY only: a `--basis` this call chooses would otherwise stay
    selected for every later in-process solve on the worker (momwire#2184's
    class; tests/conftest.py's `_portal_engine_restored` names it).
    """
    out = io.StringIO()
    with nec_portal.engine_scope():
        rc = portal_main(list(argv or []), io.StringIO(decks), out, io.StringIO())
    assert rc == 0
    return out.getvalue()


def same_printout(left: str, right: str) -> bool:
    a = CAPTURE.canonicalize_timings(left)
    b = CAPTURE.canonicalize_timings(right)
    if a != b and os.environ.get("MOMWIRE_403_DUMP"):
        # Diagnostic tap, kept from the momwire#403 hunt: byte-oracle
        # mismatches only ever reproduced under a loaded full-suite xdist
        # run, where no debugger reaches. Set the env var to a directory and
        # every mismatch drops its canonicalized (served, stock) pair there
        # for offline diffing.
        import time as _time

        stamp = f"{os.getpid()}-{_time.monotonic_ns()}"
        root = Path(os.environ["MOMWIRE_403_DUMP"])
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{stamp}-served.txt").write_text(a)
        (root / f"{stamp}-stock.txt").write_text(b)
    return a == b


# --------------------------------------------------------------------------
# the client is thin — the entire premise
# --------------------------------------------------------------------------


@pytest.mark.integration
def test_the_client_imports_neither_momwire_nor_numpy():
    """The saving IS this import not happening.

    ~680 ms of the measured ~1 s engine lifetime was Python plus NumPy plus
    momwire's first fill; a client that imported the package to find out its
    own version would hand all of it straight back, and would do so invisibly
    — everything else would still work. Checked in a fresh interpreter that
    runs the client's real entry point on its most import-hungry path (the
    version probe reads distribution metadata), then asks what got loaded.
    """
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys\n"
            "sys.argv = ['momwire-nec2c-shared', '-version']\n"
            "try:\n"
            "    runpy.run_module('momwire_nec2c_client', run_name='__main__')\n"
            "except SystemExit:\n"
            "    pass\n"
            "print(sorted(m for m in sys.modules "
            "if m.split('.')[0] in ('numpy', 'scipy', 'momwire')), file=sys.stderr)\n",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stderr.strip().endswith("[]"), probe.stderr
    assert probe.stdout.strip() == nec_portal.PROBE_VERSION


def test_no_line_of_the_client_imports_momwire():
    """The rule above, at the source, where a lazy import inside a function
    would hide from any check of what got loaded at start-up.

    The one sanctioned exception is ``--selftest``, which ``execv``s the real
    module: a smoke test is not a live session, and it is an exec rather than
    an import precisely so the fast path cannot reach it.
    """
    source = Path(client.__file__).read_text()
    offenders = [
        f"{number}: {line.strip()}"
        for number, line in enumerate(source.splitlines(), 1)
        if re.match(r"\s*(import|from)\s+(momwire|numpy|scipy)\b", line)
    ]
    assert not offenders, (
        "the client must import stdlib only; found:\n  " + "\n  ".join(offenders)
    )


def test_the_version_probe_is_the_stock_engines_answer():
    """Reconstructed, not imported — so it has to be pinned against the
    original. The removed flag's refusal is restated the same way
    (momwire#1658), so it is pinned beside it."""
    assert client.probe_version() == nec_portal.PROBE_VERSION
    assert client._REMOVED_FLAG_REFUSAL == nec_portal.REMOVED_FLAG_REFUSAL


def test_the_removed_legacy_probe_flag_is_refused_before_any_server(
    monkeypatch, capsys
):
    """The thin client refuses ``--legacy-probe`` (removed in 0.83.0,
    momwire#1658) in the stock engine's words, on stdout with 3 -- before
    the probe, the selftest or a spawn can act on a dialog line that still
    carries it."""
    monkeypatch.setattr(sys, "argv", ["momwire-nec2c-shared"])
    monkeypatch.setattr(client._mech, "pin_cpu_env", lambda: {})
    for argv in (["--legacy-probe", "-version"], ["--cache", "--legacy-probe"]):
        assert client.main(argv) == 3
        captured = capsys.readouterr()
        assert captured.out == (
            "--legacy-probe was removed in momwire 0.83.0; "
            "drop it from the portal dialog command line\n"
        )


@pytest.mark.integration
def test_the_version_probe_answers_without_a_server(runtime):
    """SimNEC probes at configure time and at every engine start. A probe that
    spawned a server would put the cold start back in the one place a user
    watches for it — and would fail on a box where the socket cannot be made
    at all."""
    probe = run_client(runtime, "", "-version")
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.splitlines() == [nec_portal.PROBE_VERSION]
    assert sockets(runtime) == [], "the probe started a server"

    # The removed flag fails the probe as the stock engine does, on stdout
    # with 3, and still without a server (momwire#1658).
    removed = run_client(runtime, "", "-version", "--legacy-probe")
    assert removed.returncode == 3, removed.stderr
    assert removed.stdout.splitlines() == [
        "--legacy-probe was removed in momwire 0.83.0; "
        "drop it from the portal dialog command line"
    ]
    assert sockets(runtime) == []


@pytest.mark.integration
def test_a_platform_without_af_unix_refuses_on_one_line(monkeypatch, capsys):
    """POSIX only, said out loud. Windows CPython gained ``AF_UNIX`` in 3.12
    and none of the spawn/lock discipline here has ever run there, so the
    client refuses rather than half-working — on one line, naming the engine
    that does work, and never as a traceback SimNEC would show as garbage."""
    monkeypatch.delattr(socket, "AF_UNIX", raising=False)
    assert client.main([]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.splitlines()) == 1
    assert "momwire-nec2c" in captured.err


# --------------------------------------------------------------------------
# the byte oracle
# --------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("name", ALL_NAMES)
def test_every_fixture_deck_answers_exactly_what_the_stock_engine_answers(
    runtime, name
):
    """The correctness claim, at full corpus width.

    The client forwards bytes and the server runs the stock frame loop, so the
    printout must be the stock printout — banner, sections, columns, the ``NX``
    echo, and since momwire#456 phase C the two NETWORK blocks of the seven
    decks that carry a ``TL`` or an ``NT``. Timings are canonicalised because
    they are wall clock; nothing else is touched.

    Two of those blocks' numbers are residuals and had to be made deterministic
    before they could be gated here rather than after: a pinned port's voltage
    read back out of the solve printed ``0.0000E+00`` or ``-0.0000E+00`` by
    BLAS thread count, and a lossless network's loss printed ``0.0000E+00`` or
    ``-8.6736E-19``. Both are snapped at the source in ``_portal``; this test
    is what would have caught them, one run in six.
    """
    deck = fixture_deck(name)
    served = run_client(runtime, deck)
    assert served.returncode == 0, served.stderr
    assert same_printout(served.stdout, stock(deck)), name
    if name in REFUSED_NAMES:
        assert "ERROR:" in served.stdout
    else:
        assert NX_ECHO.search(served.stdout), "no sentinel — SimNEC blocks forever"


@pytest.mark.integration
@pytest.mark.parametrize(
    "name",
    (
        "dipole_rp2_linear_cliff",
        "dipole_rp3_circular_cliff",
        "dipole_rp3_cliff_sommerfeld",
    ),
)
def test_pattern_dust_prints_as_exact_zero(name):
    """momwire#403's regression gate: no E column may print the angle of zero.

    A linear deck's cross-pol lands ~16 orders under the co-pol — pure fill
    round-off — and its printed magnitude AND phase move with process history
    (heap layout steers vectorized-math lane splits at the ULP level). That
    made served==stock order-sensitive: the byte oracle above reddened under
    xdist load while every serial replay of the same tests passed. The engine
    now zeroes any component under NEC's own _FIELD_FLOOR2 before it prints
    (a deliberate, documented departure from nec2c, which prints its own
    dust raw), so the whole class is gone: this asserts the cliff decks'
    pattern rows carry no sub-floor magnitudes and that every zero magnitude
    prints with a zero phase.
    """
    rows = [
        ln
        for ln in stock(fixture_deck(name)).splitlines()
        if len(ln.split()) == 12 and "LINEAR" in ln
    ]
    assert rows, f"{name}: no pattern rows found"
    for ln in rows:
        tok = ln.split()
        for mag, phase in ((tok[8], tok[9]), (tok[10], tok[11])):
            assert float(mag) == 0.0 or float(mag) > 1e-15, (
                f"{name}: sub-floor dust printed raw: {ln}"
            )
            if float(mag) == 0.0:
                assert float(phase) == 0.0, f"{name}: the angle of zero: {ln}"


def _near_field_rows(text: str) -> list[list[str]]:
    """The NEAR ELECTRIC/MAGNETIC FIELDS rows of a printout, scanned only
    between that banner and its ``Near Field Compute Time`` terminator
    (momwire#479): anchored the way ``_excitation_rows`` is, so no other
    nine-token numeric table can drift into the gate, and an absent banner
    yields no rows (which the callers assert on) instead of quietly
    matching something else."""
    rows = []
    in_block = False
    for ln in text.splitlines():
        if "NEAR ELECTRIC FIELDS" in ln or "NEAR MAGNETIC FIELDS" in ln:
            in_block = True
            continue
        if in_block:
            if ln.startswith("    Near Field Compute Time"):
                in_block = False
                continue
            tok = ln.split()
            if len(tok) != 9:
                continue
            try:
                float(tok[0])
            except ValueError:
                continue  # the column headers ("X"/"METERS") are 9 tokens too
            rows.append(tok)
    return rows


@pytest.mark.integration
def test_ne_dust_prints_as_exact_zero():
    """momwire#464's regression gate, sibling to the one above for the
    NEAR ELECTRIC/MAGNETIC FIELDS table: no E/H column may print the angle
    of zero.

    A z-oriented centre-fed dipole's field on the x-axis at the mid-plane is
    analytically zero in EX; the engine used to print the fill's rounding
    dust there instead — ``EX = 9.1237E-17`` against ``EZ = 2.6506E-01`` at
    the same point (``dipole_ne_nearfield``, x = -1/+1, y = 0, z = 0) — the
    same "angle of zero" class momwire#403 fixed for the RP table, left
    unfixed on this print path until now. Checked on both fixtures that
    exercise ``NE``/``NH`` (``fmt_near_field_row`` cannot tell which card
    produced its row): every near-field row's magnitude/phase pair is either
    exactly zero or a real, above-floor reading, and the two known dust
    cells print exact zero with exact zero phase.
    """
    for name in ("dipole_ne_nearfield", "dipole_nh_nearfield"):
        rows = _near_field_rows(stock(fixture_deck(name)))
        assert rows, f"{name}: no near-field rows found"
        for tok in rows:
            for mag, phase in ((tok[3], tok[4]), (tok[5], tok[6]), (tok[7], tok[8])):
                # The bar IS the floor: _PRINTED_DUST_FLOOR2 is applied to
                # the printed value on this path, so anything the engine let
                # through must be strictly above 1e-10. (The RP sibling's
                # 1e-15 is a loose "no dust" heuristic because its floor —
                # _FIELD_FLOOR2, a separate constant since momwire#480 — is
                # tested in the pre-rescale FFLD basis, not on the printout.)
                assert float(mag) == 0.0 or float(mag) > 1e-10, (
                    f"{name}: sub-floor dust printed raw: {tok}"
                )
                if float(mag) == 0.0:
                    assert float(phase) == 0.0, f"{name}: the angle of zero: {tok}"

    dust_rows = [
        tok
        for tok in _near_field_rows(stock(fixture_deck("dipole_ne_nearfield")))
        if tok[0] in ("-1.0000", "1.0000") and tok[2] == "0.0000"
    ]
    assert len(dust_rows) == 2, dust_rows
    for tok in dust_rows:
        assert (tok[3], tok[4]) == ("0.0000E+00", "0.00"), tok


def test_the_two_dust_floors_are_pinned_separately():
    """momwire#480's coupling gate. ``_FIELD_FLOOR2`` (nec2c's own RDPAT
    bar, tested in the pre-rescale FFLD basis) and ``_PRINTED_DUST_FLOOR2``
    (the #403/#464 departure, tested on the printed unit) are numerically
    equal and derived independently — one traces to NEC's source, the other
    to the corpus's weakest legitimate readings. Pinning both by name means
    a retune arising on either side has to edit this test and say which
    floor it intends to move; before the split, an RP-side retune moved the
    near-field bar silently in a basis where its reasoning never applied."""
    assert nec_portal._FIELD_FLOOR2 == 1.0e-20
    assert nec_portal._PRINTED_DUST_FLOOR2 == 1.0e-20


def _excitation_rows(text: str) -> list[list[str]]:
    """The STRUCTURE EXCITATION DATA rows of a printout: eleven numeric
    tokens, scanned only between that banner and the next blank-blank gap so
    no other eleven-token table can drift into the gate."""
    rows = []
    in_block = False
    for ln in text.splitlines():
        if "STRUCTURE EXCITATION DATA AT NETWORK CONNECTION POINTS" in ln:
            in_block = True
            continue
        if in_block:
            tok = ln.split()
            if len(tok) != 11:
                if not tok:
                    in_block = False
                continue
            try:
                int(tok[0])
            except ValueError:
                continue
            rows.append(tok)
    return rows


@pytest.mark.integration
def test_connection_point_dust_prints_as_exact_zero():
    """momwire#403's dust floor, third print path (the second was #477's
    near-field table): an OPEN network connection point has an analytically
    zero current, and the row derived from it — impedance V/I, admittance
    I/V, power — must print exact zeros, never ~1e-19 A residue whose sign
    moves with process history and ~1e16 Ω of noise over noise.  CI's byte
    oracle caught exactly that on ``dipole_nt_all_zero`` on the first run
    after the #476 dump tap was armed; nec2c prints its own dust there
    (1.5e-17 A, 4.3e16 Ω in the committed capture), a documented departure.

    Generic half: every excitation row's current magnitude is either exactly
    zero (with every derived column exactly zero alongside it) or a real
    reading strictly above the floor.  Specific half: the all-zero NT's open
    endpoint row, pinned column by column."""
    for name in (
        "dipole_nt_all_zero",
        "dipole_nt_network",
        "dipole_tl_network",
        "dipole_tl_shunt_crossed",
        "dipole_ex6_gyrator",
    ):
        rows = _excitation_rows(stock(fixture_deck(name)))
        assert rows, f"{name}: no excitation rows found"
        for tok in rows:
            i_mag = abs(complex(float(tok[4]), float(tok[5])))
            assert i_mag == 0.0 or i_mag > 1e-10, (
                f"{name}: sub-floor connection current printed raw: {tok}"
            )
            if i_mag == 0.0:
                assert tok[4:] == ["0.0000E+00"] * 7, (
                    f"{name}: the digits of zero: {tok}"
                )

    open_rows = [
        tok
        for tok in _excitation_rows(stock(fixture_deck("dipole_nt_all_zero")))
        if tok[0] == "2"
    ]
    assert len(open_rows) == 1, open_rows
    assert open_rows[0][4:] == ["0.0000E+00"] * 7, open_rows[0]


@pytest.mark.integration
def test_two_decks_down_one_connection_frame_the_way_the_stock_loop_does(runtime):
    """The banner belongs to the CONNECTION here, not to the process — the
    server is already warm when SimNEC's engine starts. One connection must
    therefore look exactly like one stock process: banner once, then a frame
    per ``NX``."""
    decks = fixture_deck("dipole_free_space") + fixture_deck("dipole_rp_pattern")
    served = run_client(runtime, decks)
    assert served.returncode == 0, served.stderr
    assert same_printout(served.stdout, stock(decks))
    assert len(NX_ECHO.findall(served.stdout)) == 2
    assert served.stdout.count("ANTENNA INPUT PARAMETERS") == 2


@pytest.mark.integration
def test_a_deck_arriving_by_shell_redirect_is_answered(runtime, tmp_path):
    """``momwire-nec2c-shared < dipole.nec`` — the documented command-line use,
    and the one case where stdin is a REGULAR FILE rather than a pipe.

    Regression, not hypothetical: ``epoll`` (what ``selectors`` picks on Linux)
    refuses a regular file with ``EPERM``, so the first cut of the pump died on
    every redirect while working perfectly for SimNEC. The client falls back to
    ``select``, which reports a file permanently ready — the truth about a file.
    """
    source = tmp_path / "dipole.nec"
    source.write_text(deck_ending_in_en("dipole_free_space"))
    with source.open() as handle:
        served = subprocess.run(
            CLIENT_ARGV,
            stdin=handle,
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ, "MOMWIRE_PORTAL_RUNTIME_DIR": runtime},
        )
    assert served.returncode == 0, served.stderr
    assert same_printout(served.stdout, stock(source.read_text()))


@pytest.mark.integration
def test_en_ends_the_connection_and_the_server_serves_the_next_one(runtime):
    """``EN`` ends a run (#901), which for a shared engine must mean the
    CONNECTION and not the server: a standalone ``.nec`` file redirected in
    would otherwise take the whole crew's engine down with it."""
    deck = deck_ending_in_en("dipole_free_space")
    first = run_client(runtime, deck)
    assert first.returncode == 0, first.stderr
    assert same_printout(first.stdout, stock(deck))

    second = run_client(runtime, deck)
    assert second.returncode == 0, second.stderr
    assert same_printout(second.stdout, stock(deck))
    assert len(server_pids(runtime)) == 1, "EN restarted the server"


@pytest.mark.integration
def test_a_bad_deck_costs_its_own_connection_nothing_and_the_server_nothing(runtime):
    """Residency, one level up. A deck that raises is reported and stepped
    over inside the connection, and the next connection is served by the same
    process."""
    broken = "CE bogus\nGW 1 9 0. 0. -2.5 0. 0. 2.5 0.001\nGE 0\nZZ 1\nNX\n"
    good = fixture_deck("dipole_free_space")
    served = run_client(runtime, broken + good)
    assert served.returncode == 0, served.stderr
    assert served.stdout.count("ERROR-NEC2C") == 1
    assert len(NX_ECHO.findall(served.stdout)) == 2
    assert same_printout(served.stdout, stock(broken + good))
    assert len(server_pids(runtime)) == 1


@pytest.mark.integration
def test_deck_warnings_go_to_the_server_log_not_back_down_the_socket(runtime):
    """Per-connection stderr is the server's, and there is nowhere honest to
    send it: ``NEC2Daemon`` never drains stderr (a full pipe buffer deadlocks
    the UI). The refusal contract is untouched by that — ``ERROR:`` lines live
    in the PRINTOUT and the sentinel is always answered — so the only thing
    rerouted is advice nobody was reading."""
    served = run_client(runtime, fixture_deck("split_dipole_qq_daemon_framed"))
    assert served.returncode == 0
    assert served.stderr == "", "deck stderr reached the client"
    assert "reducedField:2" in logs(runtime)


@pytest.mark.integration
def test_the_portal_daemon_logs_whether_its_accelerator_is_live(runtime):
    """momwire#740, and momwire#737 before it: "was the accelerator live" is
    the first question of every slowness report, and the answer has to be in
    the log a real deployment leaves behind rather than on the stderr nobody
    drains. The eznec daemon has said it since #739; this one has the same
    `configure` hook and said nothing.

    Asserted on a SPAWNED daemon, not a StringIO: the wording is pinned on the
    eznec side already, so what is worth proving here is that a daemon this
    client actually started writes it where a field diagnosis would go
    looking. Either verdict passes -- a box without the extensions built is
    not a failing box -- but it must have committed to one of them.
    """
    from momwire.dropin.nec5._resident import ACCEL_OK

    served = run_client(runtime, fixture_deck("dipole_free_space"))
    assert served.returncode == 0
    text = logs(runtime)
    assert ACCEL_OK in text or "PURE-PYTHON FALLBACK" in text, text


@pytest.mark.integration
def test_a_body_unterminated_at_eof_is_served_over_the_socket(runtime):
    """#458: the connection's end of input terminates the deck the way NEC's
    own reader does. Through the shared server the stream ends when the client
    closes, so a body with its NX taken off must answer exactly as the same
    deck ending in EN — a dropped deck here would reach the host as an empty
    printout with nothing on any channel it reads."""
    served = run_client(runtime, deck_body("dipole_free_space"))
    assert served.returncode == 0
    assert served.stderr == ""
    assert same_printout(served.stdout, stock(deck_ending_in_en("dipole_free_space")))


@pytest.mark.integration
def test_the_basis_flag_reaches_the_server_and_stamps_the_banner(runtime):
    """``--basis`` rides the portal-dialog command line, and the client keys
    the socket on it — so it must reach the server it names, and two entries
    differing only in the basis must be two servers."""
    deck = fixture_deck("dipole_free_space")
    default = run_client(runtime, deck)
    alternate = run_client(runtime, deck, "--basis", "sinusoidal")
    assert alternate.returncode == 0, alternate.stderr
    assert "+sin" in alternate.stdout
    assert "+sin" not in default.stdout
    assert same_printout(alternate.stdout, stock(deck, ["--basis", "sinusoidal"]))
    assert len(sockets(runtime)) == 2, "two engines shared one server"


# --------------------------------------------------------------------------
# which server: the socket is the configuration
# --------------------------------------------------------------------------


def test_the_same_engine_spelt_two_ways_is_one_server():
    """``--basis=X`` and ``--basis X`` are one engine, and bare flags do not
    care what order the dialog string put them in. Otherwise a user who
    retyped their portal entry would silently get a second 90 MB process with
    a cold cache."""
    equals, *_rest = client.split_argv(["--basis=sinusoidal", "--cache"])
    spaced, *_rest = client.split_argv(["--cache", "--basis", "sinusoidal"])
    assert client.config_key(equals, 900.0) == client.config_key(spaced, 900.0)


@pytest.mark.parametrize(
    "argv",
    [
        ["--basis", "sinusoidal"],
        ["--cache"],
        ["--cache-stats", "/tmp/one.json"],
    ],
)
def test_a_different_engine_flag_is_a_different_server(argv):
    """Two portal-dialog entries differing in any engine flag are two engines
    — the doctrine the flags already carried, now with a process behind it.
    A shared server keyed on less than the full command line would answer one
    entry's deck with the other's physics."""
    engine, *_rest = client.split_argv(argv)
    assert client.config_key(engine, 900.0) != client.config_key([], 900.0)


def test_the_key_carries_the_version_and_the_interpreter(monkeypatch):
    """An upgrade or a different venv is a different engine, and must not be
    answered by whatever is still resident from before — the one failure this
    design could produce that a user would read as a wrong answer rather than
    as a crash."""
    baseline = client.config_key([], 900.0)
    monkeypatch.setattr(
        client,
        "probe_version",
        lambda suffix=None: "NEC2 momwire-nec2c [sb] 9.9.9",
    )
    assert client.config_key([], 900.0) != baseline
    monkeypatch.undo()
    monkeypatch.setattr(sys, "executable", "/nowhere/python3")
    assert client.config_key([], 900.0) != baseline


# --- the engine is all three sources, not just the flag (momwire#628) -------
#
# `configure_engine` resolves a basis from an explicit `--basis`, from the
# executable's NAME, and from `MOMWIRE_NEC2C_BASIS`, in that order. Only the
# first is on the command line, and the command line is all `config_key` can
# see — so the other two used to be invisible to the socket identity: two
# clients that had chosen different engines collided on ONE server and the
# loser was answered under the other's physics, with a banner naming it.
# `resolve_engine` spells the choice as a flag before anything hashes or
# spawns, which is what these gates hold.


def test_the_clients_basis_roster_is_the_engines_own():
    """Duplicated because the client may not import momwire — the same trade
    `probe_version` makes — so it has to be pinned against the original. A
    basis added to the engine and not here would be REFUSED by the client of
    an engine that supports it, which is why this is a failure and not a
    comment."""
    assert list(client.BASIS_NAMES) == sorted(nec_portal._BASES)
    assert client._CHOICES == ", ".join(sorted(nec_portal._BASES))


@pytest.mark.parametrize(
    "prog,expected",
    [
        # The bare command names no basis, exactly as plain `momwire-nec2c`
        # does — `shared` is this sibling's name, not a solver.
        ("momwire-nec2c-shared", None),
        ("/opt/venv/bin/momwire-nec2c-shared", None),
        # Its own spelling.
        ("momwire-nec2c-shared-sg", "sg"),
        ("momwire-nec2c-shared-sg", "sg"),
        # The STOCK spelling, which the #528 docs teach: a user who copies
        # this command to that name has named a basis, and serving them the
        # default instead is the silent wrong answer #628 is about.
        ("momwire-nec2c-sg", "sg"),
        # Windows, and the names that select nothing.
        (
            "C:\\Program Files\\momwire-nec2c-shared-sg.exe",
            "sg",
        ),
        ("momwire-nec2c", None),
        ("python", None),
        # Windows filenames are case-insensitive and a copy is renamed by
        # hand, so the match is casefolded — the owner's rule, which this
        # duplicate exists to copy WHOLE rather than in half.
        (
            "C:\\SimNEC\\Momwire-Nec2c-Shared-Sinusoidal-Galerkin.EXE",
            "sinusoidal-galerkin",
        ),
        ("Momwire-Nec2c-Shared", None),
        # Validation is the caller's, here as in `_portal._filename_basis`.
        ("momwire-nec2c-shared-nope", "nope"),
        # A name ending AT the marker named a basis and failed to spell it.
        # `""` and not `None`: `resolve_engine` refuses an unknown basis by
        # name, and rounding this to "no basis" serves the default instead.
        ("momwire-nec2c-", ""),
        ("momwire-nec2c-shared-", ""),
    ],
)
def test_the_executable_name_selects_the_basis_the_way_the_stock_engine_does(
    prog, expected
):
    assert client.filename_basis(prog) == expected


def test_the_three_sources_keep_the_engines_own_precedence(monkeypatch):
    """`--basis` beats the filename beats the environment — `configure_engine`'s
    order, which the client now has to reproduce because it resolves first."""
    monkeypatch.setenv("MOMWIRE_NEC2C_BASIS", "hmatrix")
    flag, error = client.resolve_engine(
        ["--basis", "sg"], prog="momwire-nec2c-shared-sinusoidal"
    )
    assert error is None and flag == ["--basis", "sg"]

    name, error = client.resolve_engine([], prog="momwire-nec2c-shared-sinusoidal")
    assert error is None and name == ["--basis", "sinusoidal"]

    env, error = client.resolve_engine([], prog="momwire-nec2c-shared")
    assert error is None and env == ["--basis", "hmatrix"]

    monkeypatch.delenv("MOMWIRE_NEC2C_BASIS")
    none, error = client.resolve_engine([], prog="momwire-nec2c-shared")
    assert error is None and none == []


@pytest.mark.integration
@pytest.mark.parametrize(
    "engine,prog,env,source",
    [
        ([], "momwire-nec2c-shared", "nope", "MOMWIRE_NEC2C_BASIS"),
        ([], "momwire-nec2c-shared-nope", None, "the executable name"),
        (["--basis", "nope"], "momwire-nec2c-shared", None, "--basis"),
    ],
)
def test_an_unknown_basis_from_any_source_is_refused_naming_it(
    monkeypatch, engine, prog, env, source
):
    """The stock engine promises a typo from ANY of the three fails fast and
    nonzero at the probe, naming its source. That promise was false here on
    all three counts — the client answered `-version` locally without ever
    looking — and a typo that survived the probe became a socket whose server
    could not start."""
    if env is None:
        monkeypatch.delenv("MOMWIRE_NEC2C_BASIS", raising=False)
    else:
        monkeypatch.setenv("MOMWIRE_NEC2C_BASIS", env)
    _engine, error = client.resolve_engine(list(engine), prog=prog)
    assert error is not None
    assert "nope" in error and source in error
    assert "sg" in error, "the refusal has to say what the choices are"


@pytest.mark.integration
def test_a_basis_chosen_by_environment_or_name_is_a_different_server(monkeypatch):
    """The identity gap itself, at the hash. Both routes had produced the SAME
    digest as no selection at all, which is what put two engines on one
    socket."""
    monkeypatch.delenv("MOMWIRE_NEC2C_BASIS", raising=False)
    plain, _error = client.resolve_engine([], prog="momwire-nec2c-shared")
    baseline = client.config_key(plain, 900.0)

    named, _error = client.resolve_engine([], prog="momwire-nec2c-shared-sg")
    assert client.config_key(named, 900.0) != baseline

    monkeypatch.setenv("MOMWIRE_NEC2C_BASIS", "sg")
    from_env, _error = client.resolve_engine([], prog="momwire-nec2c-shared")
    assert client.config_key(from_env, 900.0) != baseline

    # ...and the two routes to ONE engine are one server, like `--basis=X` and
    # `--basis X` before them.
    assert client.config_key(from_env, 900.0) == client.config_key(named, 900.0)
    flagged, _error = client.resolve_engine(["--basis", "sg"])
    assert client.config_key(flagged, 900.0) == client.config_key(named, 900.0)


@pytest.mark.integration
@pytest.mark.parametrize("first,second", [("sg", None), (None, "sg")])
def test_two_clients_choosing_by_environment_do_not_share_one_server(
    runtime, first, second
):
    """momwire#628's reproduction, both orderings — whoever spawns first used
    to decide the physics for both. The second ordering is the worse one: the
    client that ASKED for sg was the one silently downgraded, and
    neither transcript carried a hint, because the banner names whatever
    actually answered rather than what was requested."""
    deck = fixture_deck("dipole_free_space")
    one = run_client(runtime, deck, env={"MOMWIRE_NEC2C_BASIS": first})
    two = run_client(runtime, deck, env={"MOMWIRE_NEC2C_BASIS": second})
    assert (one.returncode, two.returncode) == (0, 0), (one.stderr, two.stderr)

    for run, want in ((one, first), (two, second)):
        assert ("+sg" in run.stdout) is (want == "sg"), (
            f"a client that asked for {want!r} was answered by another engine"
        )
    assert len(sockets(runtime)) == 2, "two engines shared one server"


@pytest.mark.integration
def test_a_basis_chosen_by_the_executable_name_reaches_the_server(runtime, tmp_path):
    """The #528 idiom on this sibling. It used to select NOTHING — the client
    never read `argv[0]`, and the server's own is `python -m momwire.dropin.nec2c`,
    so a user who copied the command to a named-engine spelling got bspline in
    silence."""
    link = tmp_path / "momwire-nec2c-shared-sinusoidal"
    link.symlink_to(Path(client.__file__))
    deck = fixture_deck("dipole_free_space")

    named = run_client(runtime, deck, argv=[sys.executable, str(link)])
    assert named.returncode == 0, named.stderr
    assert "+sin" in named.stdout
    assert same_printout(named.stdout, stock(deck, ["--basis", "sinusoidal"]))

    bare = run_client(runtime, deck)
    assert "+sin" not in bare.stdout, "the bare command must select nothing"
    assert len(sockets(runtime)) == 2


@pytest.mark.integration
def test_the_server_is_told_its_basis_rather_than_inheriting_it(monkeypatch):
    """The point of resolving in the CLIENT rather than widening the hash.

    The server inherits its spawner's environment (`_spawn_server` passes no
    `env=`), so before #628 a basis chosen that way reached the server only by
    inheritance — invisible to the socket name, and therefore to every later
    client that found the socket already listening. Resolved into a flag, it
    rides the spawn command instead, where the identity can see it and where
    `configure_engine` takes it as EXPLICIT and never consults the
    environment at all.
    """
    monkeypatch.setenv("MOMWIRE_NEC2C_BASIS", "sg")
    engine, error = client.resolve_engine([], prog="momwire-nec2c-shared")
    assert error is None

    command = client._server_command("/tmp/x.sock", engine, 900.0, "/tmp/x.log")
    assert command[-2:] == ["--basis", "sg"]

    # And the engine's own parser reads that command as an explicit choice,
    # which is what makes the inherited environment irrelevant to the server.
    monkeypatch.setenv("MOMWIRE_NEC2C_BASIS", "sinusoidal")
    with nec_portal.engine_scope():
        rest, code = nec_portal.configure_engine(list(engine), io.StringIO())
        assert (code, rest) == (None, [])
        assert nec_portal._active_basis_name == "sg"


@pytest.mark.integration
def test_a_runtime_directory_owned_by_somebody_else_is_refused(monkeypatch, tmp_path):
    """A socket in a directory this user does not own is a socket somebody
    else can pre-empt. The ``/tmp`` fallback is the exposed case (``$XDG_RUNTIME_DIR``
    is private by construction), so ownership is checked, not assumed."""
    monkeypatch.setenv("MOMWIRE_PORTAL_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(os, "getuid", lambda: os.stat(tmp_path).st_uid + 1)
    with pytest.raises(PermissionError):
        client.runtime_dir()


@pytest.mark.integration
def test_an_over_long_socket_path_is_refused_by_the_client(monkeypatch, tmp_path):
    """``sun_path`` is 108 bytes, and a name that overruns it fails at
    ``bind()`` inside a DETACHED server — where the only symptom is a client
    waiting for a socket that will never appear. Caught in the client so the
    message names the cause."""
    deep = tmp_path / ("d" * 90)
    deep.mkdir()
    monkeypatch.setenv("MOMWIRE_PORTAL_RUNTIME_DIR", str(deep))
    with pytest.raises(ValueError, match="AF_UNIX limit"):
        client.socket_path([], 900.0)


# --------------------------------------------------------------------------
# the point of the issue: a cache that outlives the client
# --------------------------------------------------------------------------


@pytest.mark.integration
def test_a_deck_solved_by_one_invocation_is_served_to_the_next(runtime, tmp_path):
    """**The issue.** ``--cache``'s main case is a value retyped minutes later,
    and a process that lives ~1 s can never see it: by the time the user
    retypes, the engine that solved it is gone and so is its cache.

    Two SEPARATE client invocations, one deck, one server. The instrument is
    the stats file, not the printout — the whole correctness claim is that the
    printout is identical either way, so the printout cannot be the evidence.
    """
    stats = tmp_path / "stats.json"
    deck = fixture_deck("dipole_free_space")
    flags = ("--cache", "--cache-stats", str(stats))

    first = run_client(runtime, deck, *flags)
    assert first.returncode == 0, first.stderr
    assert json.loads(stats.read_text())["hits"] == 0, "nothing to hit yet"

    second = run_client(runtime, deck, *flags)
    assert second.returncode == 0, second.stderr
    tally = json.loads(stats.read_text())
    assert tally["hits"] == 1, tally
    assert tally["decks_rendered"] == 2, tally
    assert len(server_pids(runtime)) == 1, "two servers is two cold caches"
    assert same_printout(second.stdout, stock(deck)), "a hit must answer fresh bytes"


@pytest.mark.integration
def test_the_control_a_fresh_server_has_nothing_to_serve(runtime, tmp_path):
    """The control the claim above needs: the hit came from the SERVER
    surviving, not from anything the client did. Same deck, same flags, a
    runtime directory whose server has been taken away — no hit."""
    stats = tmp_path / "stats.json"
    deck = fixture_deck("dipole_free_space")
    flags = ("--cache", "--cache-stats", str(stats))

    assert run_client(runtime, deck, *flags).returncode == 0
    assert json.loads(stats.read_text())["decks_rendered"] == 1

    for pid in server_pids(runtime):
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline and sockets(runtime):
        time.sleep(0.05)
    assert sockets(runtime) == [], "the server did not go"

    assert run_client(runtime, deck, *flags).returncode == 0
    tally = json.loads(stats.read_text())
    assert tally["hits"] == 0, tally
    assert tally["decks_rendered"] == 1, "a fresh server counts from zero"
    assert len(server_pids(runtime)) == 2, "the second server never started"


# --------------------------------------------------------------------------
# warm vs cold: the corpus down ONE server that has already seen the others
# --------------------------------------------------------------------------

# The order the corpus is served in. Seeded rather than freshly random so a
# failure names an order a developer can replay: contamination between two
# decks is a property of the PAIR and its direction, and a test that shuffles
# differently every run reports it once and then hides it.
WARM_ORDER_SEED = 20260823


def _warm_order() -> list[str]:
    order = list(ALL_NAMES)
    random.Random(WARM_ORDER_SEED).shuffle(order)
    return order


@pytest.mark.integration
@pytest.mark.parametrize("cache", (False, True), ids=("nocache", "cache"))
def test_a_warm_server_answers_every_deck_exactly_as_a_cold_one(
    runtime, tmp_path, cache
):
    """**The gate the resident model actually needs.**

    ``test_every_fixture_deck_answers_exactly_what_the_stock_engine_answers``
    is the byte oracle at full corpus width, but its ``runtime`` fixture is
    per-test: every deck there meets a server that has solved NOTHING else.
    That is the one arrangement a resident engine never runs in. SimNEC holds
    one server across a session, and EZNEC's NEC-5 lane spawns per frequency
    against whatever the last point left behind — so every real answer comes
    off a server carrying state from decks this one has never heard of.

    Here the whole corpus goes down ONE server, each deck on its OWN client
    invocation (that is the process model), and each answer is gated against
    the cold stock printout. Then the same corpus goes down the SAME server in
    reverse: pass one asks "does what came before change this answer", pass two
    asks it again with every deck's predecessor set inverted, which is where an
    order-dependent leak shows and a single forward sweep cannot see it.

    The ``cache`` lane is the one with something to leak — ``--cache`` keeps a
    solver ACROSS decks, keyed by operator identity, so a key that collides
    where the operators differ serves deck A's solver to deck B and the
    printout is wrong rather than slow. The ``nocache`` lane is the control:
    it gates the module-level state that survives a connection regardless.

    Mismatches are collected rather than raised at the first, because which
    decks fail and in which pass IS the diagnosis.
    """
    stats = tmp_path / "stats.json"
    flags = ("--cache-stats", str(stats)) + (("--cache",) if cache else ())

    order = _warm_order()
    cold = {name: stock(fixture_deck(name)) for name in order}

    mismatches: list[str] = []
    for label, sweep in (("forward", order), ("reverse", list(reversed(order)))):
        for position, name in enumerate(sweep):
            served = run_client(runtime, fixture_deck(name), *flags)
            if served.returncode != 0:
                mismatches.append(
                    f"{label}[{position}] {name}: exit {served.returncode}"
                )
                continue
            if not same_printout(served.stdout, cold[name]):
                mismatches.append(f"{label}[{position}] {name}: printout differs")

    assert not mismatches, (
        f"{len(mismatches)} of {2 * len(order)} warm answers differ from cold "
        f"(seed {WARM_ORDER_SEED}):\n  " + "\n  ".join(mismatches)
    )

    # One server, or the decks were not sharing state and the test proved
    # nothing about sharing it.
    assert len(server_pids(runtime)) == 1, "the corpus did not share one server"

    # Derived, not the deck count: `resident_two_decks` carries TWO framed
    # decks on purpose, so the corpus renders more decks than it has files.
    framed = sum(
        len(re.findall(r"(?im)^\s*(?:NX|EN)\b", fixture_deck(n))) for n in order
    )
    tally = json.loads(stats.read_text())
    assert tally["decks_rendered"] == 2 * framed, tally
    if cache:
        # Without this the lane is vacuous: a cache that never served is a
        # cache that was never gated, and every answer above would be a fresh
        # solve wearing a warm server's clothes.
        assert tally["hits"] > 0, f"--cache never served across decks: {tally}"


# --------------------------------------------------------------------------
# the failure modes a resident server has and a per-burst process does not
# --------------------------------------------------------------------------


@pytest.mark.integration
def test_sixteen_clients_at_once_start_exactly_one_server(runtime):
    """The spawn race, at crew width. SimNEC fires a whole crew at the same
    instant, into a directory with no server in it — every one of them fails
    to connect, and if each then spawned, the crew would be back to N
    processes with N cold caches plus a pile of losers fighting over one
    socket path.

    The lock is what makes it one, and the gate is both halves: one server,
    and sixteen complete correct printouts. Sixteen answers from one server
    that started twice would still be wrong.
    """
    deck = fixture_deck("dipole_free_space")
    expected = stock(deck)
    crew = [
        subprocess.Popen(
            CLIENT_ARGV,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "MOMWIRE_PORTAL_RUNTIME_DIR": runtime},
        )
        for _ in range(16)
    ]
    results = [member.communicate(deck, timeout=600) for member in crew]

    for member, (out, err) in zip(crew, results):
        assert member.returncode == 0, err
        assert same_printout(out, expected), err

    assert len(sockets(runtime)) == 1
    assert len(server_pids(runtime)) == 1, logs(runtime)
    assert "another server already owns" not in logs(runtime)


@pytest.mark.integration
def test_a_client_killed_mid_solve_costs_its_own_answer_and_nothing_else(runtime):
    """SimNEC ends a session with ``Process.destroy()`` — a kill, not an EOF —
    and with one engine behind a crew that kill must not be reachable from
    one member to the rest. The solve completes (and warms the cache); its
    output is discarded because nobody is reading it; the server keeps
    serving.
    """
    deck = fixture_deck("dipole_free_space")
    assert run_client(runtime, deck).returncode == 0, "server should be warm first"
    pid_before = server_pids(runtime)

    victim = subprocess.Popen(
        CLIENT_ARGV,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env={**os.environ, "MOMWIRE_PORTAL_RUNTIME_DIR": runtime},
    )
    victim.stdin.write(deck)
    victim.stdin.flush()
    time.sleep(0.5)  # long enough for the deck to reach the server
    victim.kill()
    victim.wait(timeout=60)
    for pipe in (victim.stdin, victim.stdout):
        pipe.close()

    survivor = run_client(runtime, deck)
    assert survivor.returncode == 0, survivor.stderr
    assert same_printout(survivor.stdout, stock(deck))
    assert server_pids(runtime) == pid_before, "the server died with its client"
    assert _alive(pid_before[0])


@pytest.mark.integration
def test_the_server_exits_after_its_idle_timeout_and_removes_its_socket(runtime):
    """Nobody comes back. A server that outlived every session would leave a
    90 MB process per engine configuration on a box whose owner never asked
    for one, and a socket file to trip over next time.

    Two seconds here for the same reason the default is 900: the number is a
    parameter, and the behaviour is what is being tested.
    """
    deck = fixture_deck("dipole_free_space")
    served = run_client(runtime, deck, "--idle-timeout", "2")
    assert served.returncode == 0, served.stderr
    assert len(sockets(runtime)) == 1
    (pid,) = server_pids(runtime)

    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline and (sockets(runtime) or _alive(pid)):
        time.sleep(0.1)
    assert sockets(runtime) == [], "the socket outlived its server"
    assert not _alive(pid), "the server outlived its idle timeout"
    assert "idle 2s; exiting" in logs(runtime)


@pytest.mark.integration
def test_a_stale_socket_file_is_replaced_rather_than_waited_on(runtime):
    """A server killed with ``SIGKILL`` cannot unlink its own socket, so the
    next client meets a path that exists and answers nothing. Removing it is
    only safe under the spawn lock — which is where it happens — and the
    symptom of getting this wrong is an engine that never starts again until
    somebody clears a directory by hand."""
    deck = fixture_deck("dipole_free_space")
    assert run_client(runtime, deck).returncode == 0
    (pid,) = server_pids(runtime)
    os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline and _alive(pid):
        time.sleep(0.05)
    assert len(sockets(runtime)) == 1, "a SIGKILLed server tidied up after itself"

    revived = run_client(runtime, deck)
    assert revived.returncode == 0, revived.stderr
    assert same_printout(revived.stdout, stock(deck))
    assert len(server_pids(runtime)) == 2


# --------------------------------------------------------------------------
# packaging: the second console script SimNEC may be pointed at
# --------------------------------------------------------------------------

SHARED_ENTRY_POINT = "momwire-nec2c-shared"


def _console_scripts() -> dict[str, str]:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"][
        "scripts"
    ]


def test_the_shared_console_script_obeys_simnecs_filename_rules():
    """Same two traps as the stock name, and they are not softer for a sibling:
    SimNEC decides the engine — dialect, daemon class, printout offsets — off
    the FILENAME, and refuses outright any command path containing ``out``.
    A tidier name (``momwire-portal-client``) is refused with a message that
    names neither momwire nor the cause."""
    scripts = _console_scripts()
    assert scripts.get(SHARED_ENTRY_POINT) == "momwire_nec2c_client:main"
    assert "nec2c" in SHARED_ENTRY_POINT.lower()
    assert "out" not in SHARED_ENTRY_POINT.lower()
    assert "nec5" not in SHARED_ENTRY_POINT.lower()
    assert "nec42" not in SHARED_ENTRY_POINT.lower()


def test_the_stock_console_script_is_untouched():
    """The stock engine is the supported default and this issue does not move
    it. Pinned here as well as in ``test_portal.py`` because the risk being
    guarded is a future tidy-up that rewires BOTH entries at once. Its entry is
    ``momwire_serve_client:stock_main``, which pins AVX-512 off and then runs
    the portal's ``main`` (``test_stock_launcher_pin.py``)."""
    assert _console_scripts()["momwire-nec2c"] == "momwire_serve_client:stock_main"


def test_every_momwire_subpackage_is_shipped():
    """setup.py enumerates packages, and an enumeration drifts: momwire.serve
    was created (#719 U4) without an entry, every NON-editable install lost
    the subpackage — both seams import it at load, so wheels and the frozen
    exe died at import — and the editable dev install hid it until the
    Windows freeze canary went red two PRs later (#718 phase 2). This gate
    makes the tree the authority."""
    import ast

    src_root = REPO_ROOT / "src" / "momwire"
    on_disk = {"momwire"} | {
        "momwire." + str(init.parent.relative_to(src_root)).replace("/", ".")
        for init in src_root.rglob("__init__.py")
        if init.parent != src_root
    }
    setup = ast.parse((REPO_ROOT / "setup.py").read_text())
    declared = None
    for node in ast.walk(setup):
        if isinstance(node, ast.keyword) and node.arg == "packages":
            declared = {elt.value for elt in node.value.elts}
    assert declared is not None, "setup.py no longer spells packages= as a list"
    assert declared == on_disk, (
        f"setup.py packages= disagrees with src/momwire: "
        f"missing {sorted(on_disk - declared)}, stale {sorted(declared - on_disk)}"
    )


def test_the_client_module_is_shipped_as_a_top_level_module():
    """``py_modules``, not package members: the entry points must resolve
    without importing ``momwire/__init__.py``, and a wheel that shipped a
    console script without the module behind it would fail at the version
    probe on a machine with no checkout. Since #718 phase 2 there are three
    — the SimNEC client, the eznec client, and the mechanics module both
    import — held to one rule."""
    source = (REPO_ROOT / "setup.py").read_text()
    start = source.index("py_modules=[")
    py_modules = source[start : source.index("],", start)]
    for name in (
        "momwire_nec2c_client",
        "momwire_serve_client",
        "momwire_eznec_client",
    ):
        assert f'"{name}"' in py_modules, name
        assert (REPO_ROOT / "src" / f"{name}.py").is_file()


def test_the_client_entry_point_target_resolves():
    """A typo in ``module:attr`` is only discovered by a user whose SimNEC
    session dies at the version probe."""
    module_name, _, attr = _console_scripts()[SHARED_ENTRY_POINT].partition(":")
    assert attr
    entry = getattr(__import__(module_name), attr)
    assert entry is client.main
