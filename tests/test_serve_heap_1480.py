"""A resident solver keeps its large freed blocks while busy (momwire#1480).

``momwire.serve._heap.HeapKeeper`` raises glibc's mmap and trim thresholds in
a pool worker and in a server that solves in-process, and gives the blocks
back with ``malloc_trim`` once the process has been idle a while. Every case
that would really call ``mallopt`` runs in a fresh interpreter: the test
process's own heap policy is not the subject and must not move.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading

import momwire_serve_client
import pytest

from momwire.serve import _heap
from momwire.serve._heap import KEEP_ENV, HeapKeeper

_GLIBC = _heap._glibc() is not None

# Two rounds of the same large allocations; the second round's minor faults.
# 64 MiB is above glibc's largest dynamic mmap threshold (32 MiB), so without
# the kept policy every round maps fresh pages and faults them in.
_PROBE = """
import json, os, resource, sys
from momwire.serve._heap import HeapKeeper
heap = HeapKeeper()
def round_():
    heap.busy()
    blocks = [bytearray(64 << 20) for _ in range(2)]
    for b in blocks:
        b[::4096] = b"\\1" * len(b[::4096])
    del blocks
    heap.idle()
round_()
before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
round_()
after = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
print(json.dumps({"active": heap.active, "status": heap.status,
                  "faults": after - before}))
"""


def _probe(**env_over):
    env = {
        k: v
        for k, v in __import__("os").environ.items()
        if not k.startswith("MALLOC_") and k != KEEP_ENV and k != "GLIBC_TUNABLES"
    }
    env.update(env_over)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return json.loads(out.stdout)


@pytest.mark.skipif(not _GLIBC, reason="glibc only: other allocators keep their policy")
def test_a_kept_heap_does_not_fault_its_large_blocks_in_again():
    kept = _probe()
    released = _probe(**{KEEP_ENV: "0"})
    assert kept["active"], kept["status"]
    assert not released["active"]
    # 128 MiB of 4 KiB pages is 32,768 faults when they are mapped afresh
    # (fewer under transparent huge pages); kept, the round touches resident
    # pages only.
    assert released["faults"] > 1000, released
    assert kept["faults"] < 100, kept


def test_the_switch_turns_it_off():
    heap = HeapKeeper({KEEP_ENV: "0"})
    assert not heap.active
    assert KEEP_ENV in heap.status


@pytest.mark.parametrize(
    "env",
    [
        {"MALLOC_MMAP_THRESHOLD_": "131072"},
        {"MALLOC_TRIM_THRESHOLD_": "0"},
        {"GLIBC_TUNABLES": "glibc.malloc.mmap_threshold=131072"},
    ],
)
def test_a_user_s_own_glibc_malloc_settings_win(env, monkeypatch):
    calls = []
    monkeypatch.setattr(_heap, "_glibc", lambda: calls.append(1))
    heap = HeapKeeper(env)
    assert not heap.active
    assert calls == []  # the C library is never asked


def test_another_allocator_is_left_alone(monkeypatch):
    monkeypatch.setattr(_heap.sys, "platform", "darwin")
    assert _heap._glibc() is None
    monkeypatch.setattr(_heap, "_glibc", lambda: None)
    heap = HeapKeeper({})
    assert not heap.active
    assert "not glibc" in heap.status


class _FakeLibc:
    def __init__(self, accept: bool = True) -> None:
        self.accept = accept
        self.mallopt_calls: list[tuple[int, int]] = []
        self.trims = 0
        self.trimmed = threading.Event()

    def mallopt(self, param: int, value: int) -> int:
        self.mallopt_calls.append((param, value))
        return 1 if self.accept else 0

    def malloc_trim(self, pad: int) -> int:
        self.trims += 1
        self.trimmed.set()
        return 1


def test_glibc_refusing_the_thresholds_is_reported(monkeypatch):
    monkeypatch.setattr(_heap, "_glibc", lambda: _FakeLibc(accept=False))
    heap = HeapKeeper({})
    assert not heap.active
    assert "refused" in heap.status


def test_both_thresholds_are_raised(monkeypatch):
    libc = _FakeLibc()
    monkeypatch.setattr(_heap, "_glibc", lambda: libc)
    assert HeapKeeper({}).active
    assert libc.mallopt_calls == [
        (_heap._M_MMAP_THRESHOLD, _heap.KEEP_BYTES),
        (_heap._M_TRIM_THRESHOLD, _heap.KEEP_BYTES),
    ]


def test_an_idle_process_trims_and_a_new_frame_cancels_the_trim(monkeypatch):
    libc = _FakeLibc()
    monkeypatch.setattr(_heap, "_glibc", lambda: libc)
    monkeypatch.setattr(_heap, "IDLE_TRIM_SECONDS", 0.05)
    heap = HeapKeeper({})

    heap.idle()
    assert libc.trimmed.wait(5.0)
    assert libc.trims == 1

    monkeypatch.setattr(_heap, "IDLE_TRIM_SECONDS", 3600.0)
    heap.idle()
    heap.busy()  # the next frame arrived: the pending trim is cancelled
    assert heap._timer is None
    assert libc.trims == 1


def test_the_guarded_lock_holds_the_lock_and_marks_the_solve(monkeypatch):
    libc = _FakeLibc()
    monkeypatch.setattr(_heap, "_glibc", lambda: libc)
    monkeypatch.setattr(_heap, "IDLE_TRIM_SECONDS", 3600.0)
    heap = HeapKeeper({})
    lock = threading.Lock()
    guarded = heap.guard(lock)
    with guarded:
        assert lock.locked()
        assert heap._timer is None
    assert not lock.locked()
    assert heap._timer is not None  # idle again: a trim is pending
    heap.busy()


def test_one_arena_is_asked_for_only_by_an_in_process_server(monkeypatch):
    """A server solving on its connection threads needs ONE arena: a thread
    arena's heap is capped at 64 MiB, so its large blocks were mapped afresh
    whatever the threshold. A pool worker solves on its main thread and
    keeps glibc's arenas."""
    worker, server = _FakeLibc(), _FakeLibc()
    monkeypatch.setattr(_heap, "_glibc", lambda: worker)
    assert HeapKeeper({}).active
    monkeypatch.setattr(_heap, "_glibc", lambda: server)
    assert HeapKeeper({}, one_arena=True).active
    assert (_heap._M_ARENA_MAX, 1) not in worker.mallopt_calls
    assert (_heap._M_ARENA_MAX, 1) in server.mallopt_calls


def test_an_arena_count_in_the_environment_is_not_restated(monkeypatch):
    """The spawning client's (or the user's) MALLOC_ARENA_MAX governs; the
    thresholds are still raised."""
    libc = _FakeLibc()
    monkeypatch.setattr(_heap, "_glibc", lambda: libc)
    assert HeapKeeper({"MALLOC_ARENA_MAX": "4"}, one_arena=True).active
    assert (_heap._M_ARENA_MAX, 1) not in libc.mallopt_calls
    assert (_heap._M_MMAP_THRESHOLD, _heap.KEEP_BYTES) in libc.mallopt_calls


def test_the_spawned_server_runs_with_one_arena_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    env = momwire_serve_client.server_env({"PATH": "/bin"})
    assert env == {"PATH": "/bin", "MALLOC_ARENA_MAX": "1"}
    for kept in (
        {KEEP_ENV: "0"},
        {"MALLOC_ARENA_MAX": "8"},
        {"GLIBC_TUNABLES": "glibc.malloc.arena_max=2"},
    ):
        assert momwire_serve_client.server_env(kept) is None, kept
    for other in ("darwin", "win32"):
        monkeypatch.setattr(sys, "platform", other)
        assert momwire_serve_client.server_env({"PATH": "/bin"}) is None


def test_glibc_refusing_a_setting_names_it(monkeypatch):
    class _Picky(_FakeLibc):
        def mallopt(self, param, value):
            super().mallopt(param, value)
            return 0 if param == _heap._M_ARENA_MAX else 1

    monkeypatch.setattr(_heap, "_glibc", lambda: _Picky())
    heap = HeapKeeper({}, one_arena=True)
    assert not heap.active
    assert heap.status == "heap: glibc refused the arena count"
