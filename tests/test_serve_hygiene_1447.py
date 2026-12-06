"""The resident server's housekeeping (momwire#1447).

1. **Dead rendezvous files are swept.** A server killed rather than idled out
   never unlinks its ``.port`` file. Each starting server removes every other
   key's file that no server answers, and leaves a live peer's, an unparsable
   file and every other suffix alone.
2. **A thread count bounds the automatic pool.** With ``OMP_NUM_THREADS=4`` a
   16-core box logged "at most 16 worker(s)": each worker runs the count it
   inherits, so the automatic cap is now held to ``cores // threads``.
"""

from __future__ import annotations

import io
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path

import pytest

import momwire_serve_client as mech
from momwire.serve import _pool, _server
from momwire.serve._server import Server


@pytest.fixture
def room():
    path = Path(tempfile.mkdtemp(prefix="mw-"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _dead_port() -> int:
    """A loopback port nothing listens on: bound once, then closed."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind((mech.RENDEZVOUS_HOST, 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def test_the_sweep_removes_only_the_files_nobody_answers(room):
    live = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    live.bind((mech.RENDEZVOUS_HOST, 0))
    live.listen(4)
    try:
        dead = room / "aaaaaaaaaaaaaaaa.port"
        mech.publish_rendezvous(str(dead), _dead_port())
        alive = room / "bbbbbbbbbbbbbbbb.port"
        mech.publish_rendezvous(str(alive), live.getsockname()[1])
        own = room / "cccccccccccccccc.port"
        mech.publish_rendezvous(str(own), _dead_port())
        garbage = room / "dddddddddddddddd.port"
        garbage.write_bytes(b"not a port\n")
        other = room / "eeeeeeeeeeeeeeee.port.log"
        other.write_text("127.0.0.1:1\n")
        removed = _server.sweep_rendezvous(str(room), str(own))
    finally:
        live.close()
    assert removed == [str(dead)]
    assert not dead.exists()
    for kept in (alive, own, garbage, other):
        assert kept.exists(), kept.name


def test_a_file_replaced_while_it_was_probed_is_kept(room, monkeypatch):
    """A server publishing over a dead file between the probe and the
    unlink put a new file there; that one is not the one probed."""
    path = room / "aaaaaaaaaaaaaaaa.port"
    mech.publish_rendezvous(str(path), _dead_port())

    def answers_after_a_republish(address):
        mech.publish_rendezvous(str(path), address[1] + 1)
        return False

    monkeypatch.setattr(_server, "_answers", answers_after_a_republish)
    assert _server.sweep_rendezvous(str(room)) == []
    assert path.exists()


def test_a_starting_server_sweeps_dead_rendezvous_files(room, monkeypatch):
    """The fault momwire#1447 names: litter from killed servers outlives
    them. A server that starts removes it, and says so in its log."""
    monkeypatch.setenv(mech.TRANSPORT_ENV, mech.TCP)
    stale = room / "0123456789abcdef.port"
    mech.publish_rendezvous(str(stale), _dead_port())
    log = io.StringIO()
    server = Server(
        str(room / "fedcba9876543210.port"),
        idle_timeout=3600.0,
        log=log,
        connection=lambda *_args: None,
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        assert server.listening.wait(10), "the server never started listening"
        deadline = time.monotonic() + 30.0
        while stale.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        while "stale rendezvous" not in log.getvalue() and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        server.stop()
        thread.join(timeout=10)
    assert not stale.exists(), log.getvalue()
    assert "removed 1 stale rendezvous file(s): 0123456789abcdef.port" in log.getvalue()


@pytest.fixture
def sixteen_cores(monkeypatch):
    monkeypatch.setattr(_pool, "physical_cores", lambda: 16)
    monkeypatch.setattr(_pool, "physical_memory", lambda: 64 << 30)


@pytest.mark.parametrize(
    ("environ", "cap"),
    [
        ({}, 16),
        ({"OMP_NUM_THREADS": "1"}, 16),
        ({"OMP_NUM_THREADS": "4"}, 4),
        ({"OMP_NUM_THREADS": " 4,2 "}, 4),
        ({"OMP_NUM_THREADS": "5"}, 3),
        ({"OMP_NUM_THREADS": "32"}, 1),
        ({"OMP_NUM_THREADS": "many"}, 16),
        ({"MOMWIRE_THREADS": "8"}, 2),
        ({"OPENBLAS_NUM_THREADS": "8"}, 2),
        ({"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "8"}, 2),
        # A Windows engine's one-thread OpenBLAS start is nobody's count.
        ({"OPENBLAS_NUM_THREADS": "1", mech.BLAS_POOL_ENV: mech.BLAS_POOL_SMALL}, 16),
        (
            {
                "OPENBLAS_NUM_THREADS": "1",
                mech.BLAS_POOL_ENV: mech.BLAS_POOL_SMALL,
                "OMP_NUM_THREADS": "4",
            },
            4,
        ),
    ],
)
def test_the_thread_count_a_worker_inherits_bounds_the_automatic_cap(
    sixteen_cores, environ, cap
):
    count, why = _pool.configured_max_workers(environ)
    assert count == cap
    threads, name = _pool.worker_threads(environ)
    if cap < 16:
        assert f"{name}={threads} threads per worker fits {cap}" in why
    else:
        assert why == f"automatic: 16 physical cores, {_pool.WORKER_MB} MB per worker"


def test_an_explicit_worker_count_is_taken_as_given(sixteen_cores):
    environ = {_pool.WORKERS_ENV: "10", "OMP_NUM_THREADS": "4"}
    assert _pool.configured_max_workers(environ) == (10, f"{_pool.WORKERS_ENV}=10")
    environ[_pool.WORKERS_ENV] = "many"
    assert _pool.configured_max_workers(environ)[0] == 4
