"""The launcher's wait for a warm answer is bounded (momwire#1822, to-do 1).

The macOS captures showed the Python launcher in a ``recv`` with no timeout,
waiting on an answer that was never coming, until CI's 120-minute job limit.
The deck-length frame removed that cause; this removes the shape: a server
that took the deck and stays silent costs the launcher
``MOMWIRE_SERVE_RECV_TIMEOUT`` seconds, after which the ladder's one-shot
answers, and the reason names the bound.
"""

from __future__ import annotations

import io
import shutil
import socket
import tempfile
import threading
from pathlib import Path

import pytest

import momwire_eznec_client as eznec_client
import momwire_serve_client as mech
from momwire.serve._server import Server


@pytest.fixture
def room():
    path = Path(tempfile.mkdtemp(prefix="mw-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(params=[mech.UNIX, mech.TCP])
def silent(request, room, monkeypatch):
    """An in-process server that reads the deck and does not answer until
    released, and the address the client is handed."""
    if request.param == mech.UNIX and not hasattr(socket, "AF_UNIX"):
        pytest.skip("this build has no AF_UNIX")
    monkeypatch.setenv(mech.TRANSPORT_ENV, request.param)
    path = str(room / f"srv{mech.address_suffix(request.param)}")
    release = threading.Event()

    def connection(conn, number, log_stream, solve_lock):
        reader = conn.makefile("rb")
        mech.read_deck_frame(reader)
        release.wait(120)
        reader.close()

    server = Server(path, idle_timeout=3600.0, log=io.StringIO(), connection=connection)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    assert server.listening.wait(10), "the server never started listening"
    monkeypatch.setattr(
        eznec_client._mech, "obtain", lambda _path, _command, _log: mech.connect(path)
    )
    yield release
    release.set()
    server.stop()
    thread.join(timeout=10)


def _bounded(call, release) -> BaseException | None:
    """Run ``call`` on a thread; fail if it is still waiting after 30 s."""
    caught: list[BaseException] = []

    def body():
        try:
            call()
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            caught.append(exc)

    worker = threading.Thread(target=body, daemon=True)
    worker.start()
    worker.join(30)
    if worker.is_alive():
        release.set()
        worker.join(10)
        pytest.fail(
            "the launcher is still waiting on a server that will never answer "
            "(momwire#1822)"
        )
    return caught[0] if caught else None


@pytest.mark.integration
def test_a_silent_server_raises_a_timeout_naming_the_bound(silent, monkeypatch):
    monkeypatch.setenv("MOMWIRE_SERVE_RECV_TIMEOUT", "1")
    exc = _bounded(lambda: eznec_client._served_bytes(b"CE\nEN\n", None, 900.0), silent)
    assert isinstance(exc, TimeoutError), exc
    assert "sent no answer in 1s (MOMWIRE_SERVE_RECV_TIMEOUT)" in str(exc)


@pytest.mark.integration
def test_a_silent_server_reaches_the_one_shot(silent, monkeypatch, tmp_path):
    """The whole launcher: the lost reply costs the bound, then rung 3."""
    monkeypatch.setenv("MOMWIRE_SERVE_RECV_TIMEOUT", "1")
    deck = tmp_path / "d.nec"
    deck.write_bytes(b"CE\nEN\n")
    out = tmp_path / "d.out"
    shots = []

    def one_shot(deck_path, printout_path, *_args):
        shots.append(deck_path)
        Path(printout_path).write_bytes(b" one-shot printout\r\n")

    monkeypatch.setattr(eznec_client, "_one_shot", one_shot)
    monkeypatch.setattr("sys.argv", ["momwire-nec5", str(deck), str(out)])
    exc = _bounded(lambda: eznec_client.main(None), silent)
    assert exc is None, exc
    assert shots == [str(deck)]
    assert out.read_bytes() == b" one-shot printout\r\n"


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        (None, 1800.0),
        ("", 1800.0),
        ("2", 2.0),
        (" 0.5 ", 0.5),
        ("1e3", 1000.0),
        ("0", 1800.0),
        ("-3", 1800.0),
        ("nan", 1800.0),
        ("inf", 1800.0),
        ("1e7", 1800.0),
        ("1_000", 1800.0),
        ("0x10", 1800.0),
        ("soon", 1800.0),
    ],
)
def test_the_bound_is_read_from_the_environment(value, seconds):
    environ = {} if value is None else {"MOMWIRE_SERVE_RECV_TIMEOUT": value}
    assert mech.recv_timeout(environ) == seconds
    assert mech.RECV_TIMEOUT == 1800.0
