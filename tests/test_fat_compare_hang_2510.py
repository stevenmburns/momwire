"""A run the fat gate (scripts/windows_fat/fat_compare.py) gives up on says
what its threads were doing.

momwire#2510: standalone.yml's linux-fat job saw the bs2 fat program's
threads copy hang once on `ab_hub16.nec` under SDE -wsm, and its log said
only `HANG ... printout incomplete (0 chars)`; the re-run passed and the
hang went with the runner. `hang_report` reads every thread of the hung
process tree from /proc before the kill (state, the syscall it sits in, the
CPU it used over one second: a deadlock sleeps in futex, a spin burns CPU)
and where it is in the program (`thread_site`: its futex word, its PC, the
return addresses on its stack), and adds gdb's backtraces where gdb can
attach.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not Path("/proc/self/task").is_dir(), reason="hang_report reads Linux /proc"
)


def _fat_compare():
    spec = importlib.util.spec_from_file_location(
        "windows_fat_compare_2510", ROOT / "scripts" / "windows_fat" / "fat_compare.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# A stand-in for a deadlocked program: one thread blocked on a lock nobody
# releases, one spinning, the main thread joined on the blocked one. It
# takes the gate's DECK OUT arguments and ignores them.
HUNG = """
import sys, threading
lock = threading.Lock()
lock.acquire()
def blocked():
    lock.acquire()
def spin():
    while True:
        pass
threading.Thread(target=blocked, name="blocked").start()
threading.Thread(target=spin, name="spin", daemon=True).start()
sys.stderr.write("stage: fill\\n")
sys.stderr.flush()
threading.Event().wait()
"""


def test_a_hang_names_each_thread_and_what_it_waits_on(tmp_path, monkeypatch, capsys):
    fc = _fat_compare()
    monkeypatch.setattr(fc, "TIMEOUT", 3)
    monkeypatch.setattr(fc, "HANG_GDB", False)
    prog = tmp_path / "hung.py"
    prog.write_text(HUNG)
    rc, stdout, body = fc.run(
        [sys.executable, str(prog)],
        tmp_path / "deck.nec",
        tmp_path / "out.txt",
        dict(os.environ, MW_EXE_COPY="threads", MOMWIRE_THREADS="2"),
    )
    assert (rc, stdout, body) == (-999, b"HANG", b"")
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("HANG ")
    assert out[0].endswith("printout incomplete (0 chars) copy threads threads 2")
    threads = [x for x in out if x.startswith("  pid ")]
    assert len(threads) == 3, out
    # the blocked lock and the waiting main thread sleep in futex, using no
    # CPU; the spinning thread is running and burns what the scheduler gives it
    futex = [x for x in threads if " syscall futex " in x]
    assert len(futex) == 2, threads
    assert all(x.endswith("cpu 0.00s/1s") for x in futex), threads
    (spin,) = [x for x in threads if x not in futex]
    assert " state R " in spin, spin
    # told apart from the sleepers' 0.00, not held to a share of a core: a busy
    # runner gave it exactly half (#2546)
    assert float(spin.rsplit("cpu ", 1)[1].split("s/")[0]) > 0.05, spin
    assert out[-1] == "  stderr: b'stage: fill\\n'"


# The same hang as a compiled program, which is what the gate runs: one thread
# blocked on a mutex in the program's own data, one spinning in its code.
HUNG_C = """
#include <pthread.h>
#include <stdio.h>
pthread_mutex_t held = PTHREAD_MUTEX_INITIALIZER;
volatile int go;
__attribute__((noinline)) void blocked_here(void) { pthread_mutex_lock(&held); go++; }
__attribute__((noinline)) void spins_here(void) { while (!go) {} }
void *blocked(void *x) { blocked_here(); return x; }
void *spin(void *x) { spins_here(); return x; }
int main(void) {
    pthread_t a, b;
    pthread_mutex_lock(&held);
    pthread_create(&a, 0, blocked, 0);
    pthread_create(&b, 0, spin, 0);
    fprintf(stderr, "ready\\n");
    pthread_join(a, 0);
    return 0;
}
"""


def _symbols(prog: Path) -> dict[str, tuple[int, int]]:
    """name -> (address, size) of each defined symbol (`nm -S`)."""
    r = subprocess.run(["nm", "-S", str(prog)], capture_output=True, text=True)
    rows = [x.split() for x in r.stdout.splitlines()]
    return {x[3]: (int(x[0], 16), int(x[1], 16)) for x in rows if len(x) == 4}


@pytest.mark.skipif(
    platform.machine() != "x86_64" or not (shutil.which("gcc") and shutil.which("nm")),
    reason="thread_site reads x86-64 registers; the program needs gcc and nm",
)
def test_a_hang_names_where_each_thread_is_in_the_program(tmp_path):
    """Without gdb, which Yama's ptrace_scope=1 refuses here: the futex word a
    sleeping thread waits on and the code a spinning one runs, both as
    offsets into the program."""
    fc = _fat_compare()
    src, prog = tmp_path / "hung.c", tmp_path / "hung"
    src.write_text(HUNG_C)
    cmd = ["gcc", "-O1", "-fPIE", "-pie", "-pthread", "-o", str(prog), str(src)]
    subprocess.run(cmd, check=True)
    sym = _symbols(prog)
    p = subprocess.Popen([str(prog)], stderr=subprocess.PIPE)
    try:
        assert p.stderr.readline() == b"ready\n"
        time.sleep(0.5)  # both threads at their waits
        report = fc.hang_report(p.pid, gdb=False)
        again = fc.hang_report(p.pid, gdb=False)
        assert p.poll() is None  # read, not ended
    finally:
        p.kill()
        p.communicate()
    held = f"futex word hung+{sym['held'][0]:#x} = 2;"
    for lines in (report, again):
        assert sum(held in x for x in lines) == 1, lines
        pcs = [
            int(x.split("pc hung+")[1].split(";")[0], 16)
            for x in lines
            if "pc hung+" in x
        ]
        at, size = sym["spins_here"]
        assert len(pcs) == 1 and at <= pcs[0] < at + size, (lines, sym)
        # the blocked thread is in libc: its caller is on its stack
        (site,) = [x for x in lines if held in x]
        at, size = sym["blocked_here"]
        stack = [int(w.split("+")[1], 16) for w in site.split("; stack ")[1].split()]
        assert any(at < w <= at + size for w in stack), (site, sym)


def test_a_run_that_ended_and_left_its_pipes_open_says_so(
    tmp_path, monkeypatch, capsys
):
    """SDE's `pind` holds the program's stdout and stderr and is no child of
    it, so a wait for the output can outlive the program. The report says
    that the program had ended and who held the pipes, and the gate goes on."""
    fc = _fat_compare()
    monkeypatch.setattr(fc, "TIMEOUT", 2)
    monkeypatch.setattr(fc, "KILL_WAIT", 1)
    monkeypatch.setattr(fc, "HANG_GDB", False)
    # the program leaves a process of its own session behind, and exits 3
    left = tmp_path / "left.pid"
    sh = f"setsid sleep 60 & echo $! > {left}; exit 3"
    try:
        rc, _, _ = fc.run(
            ["sh", "-c", sh],
            tmp_path / "deck.nec",
            tmp_path / "out.txt",
            dict(os.environ),
        )
        holder = int(left.read_text())
    finally:
        os.kill(int(left.read_text()), signal.SIGKILL)
    assert rc == -999
    out = capsys.readouterr().out
    assert f"the program had exited (3); its pipes are held by {holder}" in out
    assert f"  pid {holder} tid {holder} 'sleep' state S" in out


def test_no_report_for_a_process_that_is_gone():
    fc = _fat_compare()
    assert fc.hang_report(2**22 + 12345, gdb=False) == []
