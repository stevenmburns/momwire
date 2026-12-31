"""A run the fat gate (scripts/windows_fat/fat_compare.py) gives up on says
what its threads were doing.

momwire#2510: standalone.yml's linux-fat job saw the bs2 fat program's
threads copy hang once on `ab_hub16.nec` under SDE -wsm, and its log said
only `HANG ... printout incomplete (0 chars)`; the re-run passed and the
hang went with the runner. `hang_report` reads every thread of the hung
process tree from /proc before the kill (state, the syscall it sits in, the
CPU it used over one second: a deadlock sleeps in futex, a spin burns CPU)
and adds gdb's backtraces where gdb can attach.
"""

from __future__ import annotations

import importlib.util
import os
import sys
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


def test_no_report_for_a_process_that_is_gone():
    fc = _fat_compare()
    assert fc.hang_report(2**22 + 12345, gdb=False) == []
