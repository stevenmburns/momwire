"""A resident solver keeps its large freed blocks while busy (momwire#1480).

glibc gives a request above its mmap threshold (dynamic, at most 32 MiB on
64-bit) its own ``mmap`` and returns it to the kernel on ``free``. A
resident server solving a deck of ~1,500 segments allocates arrays above
that size at every frequency, so every frequency faulted its pages in
again, and with several solver threads faulting at once the kernel time
grew faster than the faults. Haswell i7-4770K (4 cores), an invented
1,500-segment, 3-frequency deck through the nec5 daemon, one client,
7 interleaved repeats, medians:

=========  =================  ================  ==================
threads    wall               system time       minor faults
=========  =================  ================  ==================
1          3.83 -> 3.68 s     0.16 -> 0.01 s    38,189 -> 929
default    1.46 -> 1.21 s     0.91 -> 0.01 s    43,751 -> 367
8          1.82 -> 1.08 s     5.46 -> 0.06 s    53,278 -> 367
=========  =================  ================  ==================

Decks whose arrays stay under the threshold (a 400-segment deck, a
21-segment one) neither fault nor move.

So the process raises the mmap and trim thresholds once at start-up: a large
block then comes from the heap and goes back to it, and the next frequency
or deck reuses pages already resident. A pool worker solves on its main
thread, in the main arena, and that is all it needs. A server that solves
in its own process does so on a connection thread, in a thread arena whose
heap glibc caps at 64 MiB -- the blocks above that were mapped afresh
whatever the threshold -- so it also runs with ONE arena: its solves are
serialised under one lock, so there is no allocator contention to give up.
glibc fixes its arena limit at the first thread's first allocation, so the
spawning client asks for it in the environment
(``momwire_serve_client.server_env``); ``one_arena`` is the best effort for a
server started some other way. The nec2c server on the deck above went
1.63 -> 0.92 s for one client and 12.8 -> 7.2 s for a crew of 8.

The answers are the same bytes: 80 EZNEC fixture decks and the 3 invented
ones through the nec5 daemon, and the invented ones through the nec2c
server, at 8 threads and at the default, against the code before this
module (172 printouts, 0 differ).

The cost would be resident memory: a process that has solved a big deck
would hold its peak. A timer gives it back -- ``malloc_trim(0)`` once the
process has been idle for :data:`IDLE_TRIM_SECONDS` -- so decks arriving
back to back stay warm and a server left idle shrinks, to less than it held
before (``malloc_trim`` also returns free pages inside the heap).

glibc only. macOS and Windows have other allocators with other policies, and
musl's ``mallopt`` does nothing; on all of them this is a no-op and the log
says so. A user who has set glibc's own malloc environment
(``MALLOC_*`` or ``GLIBC_TUNABLES``) keeps it: their setting wins, untouched.
``MOMWIRE_SERVE_KEEP_HEAP=0`` turns it off.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading

KEEP_ENV = "MOMWIRE_SERVE_KEEP_HEAP"

# <malloc.h>
_M_TRIM_THRESHOLD = -1
_M_MMAP_THRESHOLD = -3
_M_ARENA_MAX = -8

# Both thresholds. 1 GiB: above any array a worker inside the memory cap
# allocates. glibc 2.39 accepts it; ``mallopt`` returns 0 when a glibc
# refuses, which is reported in the log rather than assumed.
KEEP_BYTES = 1 << 30

# How long a process idles before it returns its kept blocks. Long enough
# that decks a person sends by hand, seconds apart, find their pages warm: at
# 5 s, a deck arriving 8 s after the last refaulted its first frequency and
# kept only half the gain (the nec2c server, 1,500 segments: 1.11 s against
# 0.92 s at 60 s, from 1.63 s with nothing kept).
IDLE_TRIM_SECONDS = 60.0

_GLIBC_ENVS = (
    "MALLOC_MMAP_THRESHOLD_",
    "MALLOC_TRIM_THRESHOLD_",
    "MALLOC_TOP_PAD_",
    "MALLOC_MMAP_MAX_",
)
_GLIBC_TUNABLES = ("mmap_threshold", "trim_threshold", "top_pad", "mmap_max")
_ARENA_ENVS = ("MALLOC_ARENA_MAX", "MALLOC_ARENA_TEST")


def _glibc():
    """The process's own C library when it is glibc, else None."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(None)
    except OSError:
        return None
    # glibc exports it; musl, whose mallopt does nothing, does not.
    return libc if hasattr(libc, "gnu_get_libc_version") else None


class HeapKeeper:
    """``busy()`` when a frame starts, ``idle()`` when it is answered."""

    def __init__(self, environ=None, *, one_arena: bool = False) -> None:
        env = os.environ if environ is None else environ
        self._libc = None
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()
        if env.get(KEEP_ENV, "").strip() == "0":
            self.status = f"heap: released per block ({KEEP_ENV}=0)"
            return
        tunables = env.get("GLIBC_TUNABLES", "")
        named = [n for n in _GLIBC_ENVS if env.get(n)]
        if named or any(f"glibc.malloc.{t}" in tunables for t in _GLIBC_TUNABLES):
            self.status = "heap: glibc thresholds from the environment kept"
            return
        # An arena count in the environment (the spawning client sets one,
        # ``momwire_serve_client.server_env``) already governs, and is the
        # only setting that reaches every thread; the call below is the
        # best effort for a server started some other way.
        one_arena = one_arena and not (
            any(env.get(n) for n in _ARENA_ENVS) or "glibc.malloc.arena" in tunables
        )
        libc = _glibc()
        if libc is None:
            self.status = "heap: allocator's own policy (not glibc)"
            return
        refused = [
            name
            for name, param, value in (
                ("mmap threshold", _M_MMAP_THRESHOLD, KEEP_BYTES),
                ("trim threshold", _M_TRIM_THRESHOLD, KEEP_BYTES),
                *((("arena count", _M_ARENA_MAX, 1),) if one_arena else ()),
            )
            if not libc.mallopt(param, value)
        ]
        if refused:
            self.status = f"heap: glibc refused the {', '.join(refused)}"
            return
        self._libc = libc
        self.status = (
            f"heap: large blocks kept while busy, trimmed after "
            f"{IDLE_TRIM_SECONDS:g} s idle"
        )

    @property
    def active(self) -> bool:
        return self._libc is not None

    def busy(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    def idle(self) -> None:
        if self._libc is None:
            return
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(IDLE_TRIM_SECONDS, self.trim)
            self._timer.daemon = True
            self._timer.start()

    def guard(self, lock):
        """``lock`` as a context manager that also marks the solve it holds
        busy, for a server that solves in its own process under one lock."""
        return _Guarded(lock, self)

    def trim(self) -> None:
        """Give the kept blocks back. Safe beside a solve (glibc locks each
        arena), and only ever a speed question if one starts meanwhile."""
        if self._libc is not None:
            self._libc.malloc_trim(0)


class _Guarded:
    def __init__(self, lock, keeper: HeapKeeper) -> None:
        self._lock = lock
        self._keeper = keeper

    def __enter__(self):
        self._lock.acquire()
        self._keeper.busy()
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._keeper.idle()
        finally:
            self._lock.release()
