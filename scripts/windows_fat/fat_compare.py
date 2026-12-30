"""The fat executable's printouts, byte for byte against the one-variant builds.

    python scripts/windows_fat/fat_compare.py FAT VARIANT SINGLE DECK_OR_DIR [...]
        [--auto] [--sde SDE --cpu CPU] [--coretype NAME] [--copies policy,threads]

Every `*.nec` under the DIRs (and every DECK named) is answered by FAT with MOMWIRE_FORCE_VARIANT=
VARIANT and by SINGLE (the one-variant executable of that VARIANT), each
twice: at the size policy's thread count (mostly the serial copy, on these
decks) and through the threaded copy (MW_EXE_COPY=threads), so all four of
the fat build's copies are reached. The printouts must be the same bytes, and
so must the exit status and stdout. Prints one line per mismatch and the
counts; exits 1 on any mismatch, or when nothing was compared.

--auto: FAT picks its own variant by CPU (no MOMWIRE_FORCE_VARIANT).
--by-name: FAT is a copy under a deprecated variant name
(`momwire-nec5-razor2p-sse2.exe`, momwire#2090) and picks the variant that
name asks for (no MOMWIRE_FORCE_VARIANT); every printout it writes must
end line 2 with the rename note, which is the one difference allowed and is
removed before the bytes are compared. The note is in the form line 2's
79-column rule leaves it (`_printout.compose_stamp`, momwire#2201): "(renamed
from <its file stem>)" where it fits, "(renamed from -<variant>)" where it
does not (a deck whose `CM momwire: pair_reuse` card adds "+pair_reuse" to a
razor2p line 2), "(renamed)" last (`rename_notes`).
--sde/--cpu: both run under Intel SDE emulating CPU (`wsm`, `snb`, `hsw`),
which faults on any instruction that CPU lacks. Both, not FAT alone: the
DLLs beside them (OpenBLAS, the UCRT's math, the VC++ runtime) pick their
own kernels by CPUID too, so only the same emulated CPU makes the same bytes.
--sde-extra: more SDE options, comma-separated (`-chip_check_exe_only`: fault
only on the executable's own instructions, not the DLLs').
--coretype: OPENBLAS_CORETYPE for both.
--mask-times: the measured-time lines (the NEC-4.2 slot's FILL= and MATRIX
... TIME, RUN TIME) read as `<t>` on both sides before the bytes are
compared, as standalone.yml's linux-nec42 jobs mask them.
--arrays: each run writes its arrays (MW_EXE_ARRAYS, the C++ route's
finished runs) to a directory of its own, and the two directories must hold
the same files, byte for byte.

A run that HANGS (no exit within TIMEOUT) is reported before it is killed
(`hang_report`, momwire#2510): every thread of it and of its children, from
/proc, with its state, the syscall it sits in and the CPU it used over one
second (a deadlock sleeps in futex; a spin or a slow run burns CPU), then a
gdb backtrace of every thread where gdb can attach, and the stderr the run
had written. Linux only; elsewhere the HANG line stands alone.

A printout that differs is followed by its first differing lines, fat's
then the one-variant build's (`differing_lines`), so an intermittent
difference names its cell in the log of the run that saw it (momwire#2456:
the job ran again green and the bytes were gone).

Before the bytes are compared, both sides read `<x>` in the two round-off
cells of an EZNEC probe row (`mask_probe_cells`, momwire#2456): an ANTENNA
INPUT PARAMETERS row whose impedance prints a real part of exactly
1.0000E+10 and whose admittance prints a real part of exactly 1.0000E-10.
Its current is ~1e-9 A, so the printed reactance and susceptance are
round-off whose sign and size follow summation order, and they flipped
between the fat and one-variant builds on one deck in ~2100 (twice in two
runs). Every other cell of the row, the voltage, current, R, G and power,
is still compared. The counts line says how many printouts were equal only
after the mask, and each one is named on a MASKED line.

The Linux fat programs (momwire#2228, scripts/linux_fat/) are gated with this
script too: it names no platform, only the two executables.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TIMEOUT = 900
# a hung run's gdb backtraces (`hang_report`); MW_HANG_GDB=0 turns them off
HANG_GDB = os.environ.get("MW_HANG_GDB", "1") != "0"


def rename_notes(stem: str) -> list[bytes]:
    """The rename note's forms, longest first, each with the blank that joins
    it to line 2: the whole old name, then what follows the basis name in it
    (`_printout._short_rename`), then the bare note."""
    forms = [f"(renamed from {stem})"]
    for basis in ("razor2p", "bs2", "sinusoidal"):
        at = stem.find(basis)
        if at >= 0 and stem[at + len(basis) :]:
            forms.append(f"(renamed from {stem[at + len(basis) :]})")
            break
    forms.append("(renamed)")
    return [f" {form}".encode() for form in forms]


def strip_rename(body: bytes, notes: list[bytes]) -> tuple[bytes, bool]:
    """`body` with the rename note cut from the end of every header's line 2
    (`" momwire <version> <basis> <variant>..."`; a chained or streamed deck
    writes one header per structure), each line's CR kept, and whether every
    such line carried one. The served notes under line 2 (`" momwire: "`)
    are not line 2s."""
    lines = body.split(b"\n")
    seen = noted = 0
    for k, line in enumerate(lines):
        if not line.startswith(b" momwire ") or k == 0:
            continue
        seen += 1
        cr = line.endswith(b"\r")
        core = line[:-1] if cr else line
        for note in notes:
            if core.endswith(note):
                lines[k] = core[: -len(note)] + (b"\r" if cr else b"")
                noted += 1
                break
    return b"\n".join(lines), seen > 0 and noted == seen


# the measured-time lines (standalone.yml linux-nec42's `mask`)
TIME_LINES = re.compile(
    rb"^(?P<k>( +FILL=| RUN TIME =| +MATRIX [^\r\n]*TIME))[^\r\n]*", re.M
)


def mask_times(body: bytes) -> bytes:
    return TIME_LINES.sub(rb"\g<k><t>", body)


# an ANTENNA INPUT PARAMETERS row at a 1e10-ohm probe: ... R=1.0000E+10 X
# G=1.0000E-10 B ...; X and B are round-off (module docstring). The blanks
# before X and B go with them: a minus sign takes one of them, so a sign
# flip moves the column.
PROBE_ROW = re.compile(
    rb"(?P<r> 1\.0000E\+10) +-?\d\.\d{4}E[+-]\d\d"
    rb"(?P<g> +1\.0000E-10) +-?\d\.\d{4}E[+-]\d\d"
)


def mask_probe_cells(body: bytes) -> bytes:
    return PROBE_ROW.sub(rb"\g<r> <x>\g<g> <x>", body)


# the most differing lines a printout difference prints
DIFF_LINES = 6


def differing_lines(fat: bytes, one: bytes, limit: int = DIFF_LINES) -> list[str]:
    """The first `limit` lines where `fat` and `one` differ, each as
    `  line N fat: ...` then `  line N one: ...` (CR dropped, a missing line
    read as `<none>`), then a count of the rest."""
    a, b = fat.split(b"\n"), one.split(b"\n")
    out: list[str] = []
    rest = 0
    for k in range(max(len(a), len(b))):
        x = a[k].rstrip(b"\r") if k < len(a) else None
        y = b[k].rstrip(b"\r") if k < len(b) else None
        if x == y:
            continue
        if len(out) >= 2 * limit:
            rest += 1
            continue
        for who, line in (("fat", x), ("one", y)):
            text = "<none>" if line is None else line.decode(errors="replace")
            out.append(f"  line {k + 1} {who}: {text}")
    if rest:
        out.append(f"  ... {rest} more differing lines")
    return out


def arrays_of(d: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(d)): p.read_bytes()
        for p in sorted(d.rglob("*"))
        if p.is_file()
    }


# x86-64 syscall numbers a hung thread is likely to sit in (/proc/.../syscall)
_SYSCALLS = {
    "0": "read",
    "7": "poll",
    "24": "sched_yield",
    "35": "nanosleep",
    "61": "wait4",
    "202": "futex",
    "230": "clock_nanosleep",
    "281": "epoll_pwait",
}


def _descendants(pid: int) -> list[int]:
    """`pid` and every process under it (an SDE launcher runs the program
    as its child), from /proc/<pid>/task/<tid>/children."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop(0)
        out.append(p)
        try:
            for t in Path(f"/proc/{p}/task").iterdir():
                todo += [int(c) for c in (t / "children").read_text().split()]
        except OSError:
            continue
    return out


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return "?"


def _cpu_ticks(task: Path) -> int:
    try:
        fields = _read(task / "stat").rsplit(")", 1)[1].split()
        return int(fields[11]) + int(fields[12])  # utime + stime
    except (IndexError, ValueError):
        return -1


def hang_report(pid: int, *, gdb: bool = True) -> list[str]:
    """What a hung run's threads are doing, read before it is killed
    (momwire#2510: the bs2 fat program's threads copy hung once under SDE
    -wsm and the job's log said only that it hung)."""
    if not Path(f"/proc/{pid}").is_dir():
        return []
    pids = _descendants(pid)
    tasks = [t for p in pids for t in sorted(Path(f"/proc/{p}/task").glob("*"))]
    before = {t: _cpu_ticks(t) for t in tasks}
    time.sleep(1.0)
    hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    lines = []
    for t in tasks:
        stat = _read(t / "stat")
        comm = stat[stat.find("(") + 1 : stat.rfind(")")]
        state = stat.rsplit(")", 1)[-1].split()[:1]
        sc = _read(t / "syscall").split()
        call = _SYSCALLS.get(sc[0], sc[0]) if sc else "?"
        spent = (_cpu_ticks(t) - before[t]) / hz
        lines.append(
            f"  pid {t.parent.parent.name} tid {t.name} {comm!r} state"
            f" {state[0] if state else '?'} syscall {call} wchan {_read(t / 'wchan')}"
            f" cpu {spent:.2f}s/1s"
        )
    if gdb and shutil.which("gdb"):
        # where gdb may attach (Yama's ptrace_scope=1 refuses a process that
        # is not gdb's own descendant; the /proc lines above stand anyway)
        for p in pids[1:] or pids:
            cmd = ["gdb", "-p", str(p), "-batch", "-ex", "thread apply all bt 25"]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            except (OSError, subprocess.TimeoutExpired):
                continue
            bt = [x for x in r.stdout.splitlines() if x.startswith(("Thread", "#"))]
            if bt:
                lines.append(f"  gdb pid {p}:")
                lines += ["    " + x for x in bt[:400]]
    return lines


def run(
    cmd: list[str], deck: Path, out: Path, env: dict[str, str]
) -> tuple[int, bytes, bytes]:
    p = subprocess.Popen(
        [*cmd, str(deck), str(out)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        stdout, stderr = p.communicate(timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        text = out.read_text(errors="replace") if out.exists() else ""
        report = hang_report(p.pid, gdb=HANG_GDB)
        p.kill()
        _, stderr = p.communicate()
        out.unlink(missing_ok=True)
        print(
            f"HANG {cmd[-1]} {deck}: printout"
            f" {'complete' if 'RUN TIME' in text else 'incomplete'} ({len(text)} chars)"
            f" copy {env.get('MW_EXE_COPY', 'policy')}"
            f" threads {env.get('MOMWIRE_THREADS', 'policy')}",
            *report,
            f"  stderr: {stderr[-2000:]!r}",
            sep="\n",
            flush=True,
        )
        return -999, b"HANG", b""
    body = out.read_bytes() if out.exists() else b""
    out.unlink(missing_ok=True)  # the next run writes the same path
    if b"SDE-ERROR" in stderr:
        # an instruction the emulated CPU lacks: a failure even when both
        # executables fault alike (run 44010094276 counted those as equal)
        print(f"SDE FAULT {cmd[-1]} {deck}: {stderr[-400:]!r}", flush=True)
        return -998, b"SDE-ERROR", b""
    if p.returncode != 0:
        print(
            f"exit {p.returncode & 0xFFFFFFFF:#010x} {cmd[-1]} {deck}: {stderr[-400:]!r}",
            flush=True,
        )
    return p.returncode, stdout, body


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fat")
    ap.add_argument("variant", choices=("avx2", "sse2"))
    ap.add_argument("single")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--by-name", action="store_true")
    ap.add_argument("--sde")
    ap.add_argument("--cpu")
    ap.add_argument("--sde-extra", default="", help="comma-separated SDE options")
    ap.add_argument("--coretype")
    ap.add_argument("--copies", default="policy,threads")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mask-times", action="store_true")
    ap.add_argument("--arrays", action="store_true")
    a = ap.parse_args(argv)
    extra = [x for x in a.sde_extra.split(",") if x]
    wrap = [a.sde, f"-{a.cpu}", *extra, "--"] if a.sde else []
    fat_cmd = [*wrap, a.fat]
    one_cmd = [*wrap, a.single]
    decks = sorted(
        {Path(d)} if Path(d).is_file() else set(Path(d).rglob("*.nec")) for d in a.dirs
    )
    decks = sorted(set().union(*decks))
    copies = a.copies.split(",")
    # line 2's tail, after the blank that joins it (exe_name.h), in each
    # form the 79-column rule may leave it
    notes = rename_notes(Path(a.fat).stem)
    note = notes[0]
    work = Path(tempfile.mkdtemp())
    jobs = [(i, deck, copy) for i, deck in enumerate(decks) for copy in copies]

    def one(job):
        i, deck, copy = job
        env = dict(os.environ)
        env["MOMWIRE_FORCE_VARIANT"] = a.variant
        env.pop("MOMWIRE_THREADS", None)
        if a.coretype:
            env["OPENBLAS_CORETYPE"] = a.coretype
        if copy == "threads":
            env["MW_EXE_COPY"] = "threads"
            env["MOMWIRE_THREADS"] = "2"
        else:
            env.pop("MW_EXE_COPY", None)
        fat_env = dict(env)
        if a.auto or a.by_name:
            fat_env.pop("MOMWIRE_FORCE_VARIANT", None)
        # the same printout path for both, in case a printout names it
        out = work / f"{i}-{copy}.out"
        arrays = []
        if a.arrays:
            for who, e in (("fat", fat_env), ("one", env)):
                d = work / f"{i}-{copy}-{who}.arrays"
                d.mkdir()
                e["MW_EXE_ARRAYS"] = str(d)
                arrays.append(d)
        x = run(fat_cmd, deck, out, fat_env)
        y = run(one_cmd, deck, out, env)
        if a.mask_times:
            x = (x[0], x[1], mask_times(x[2]))
            y = (y[0], y[1], mask_times(y[2]))
        if arrays:
            fa, oa = (arrays_of(d) for d in arrays)
            for d in arrays:
                shutil.rmtree(d, ignore_errors=True)
            # the arrays ride with the printout: a difference in either is one
            x = (x[0], x[1], x[2], fa)
            y = (y[0], y[1], y[2], oa)
        noted = None
        if a.by_name and x[0] >= 0:
            body, noted = strip_rename(x[2], notes)
            x = (x[0], x[1], body, *x[3:])
        # the raw bytes ride along: a difference the mask does not cover
        # still prints its cells as they were written
        raw = (x[2], y[2])
        x = (x[0], x[1], mask_probe_cells(x[2]), *x[3:])
        y = (y[0], y[1], mask_probe_cells(y[2]), *y[3:])
        masked = raw[0] != raw[1] and x[2] == y[2]
        return deck, copy, x, y, noted, masked, raw

    same = differ = refused = faulted = nonzero = unnoted = n_arrays = 0
    n_masked = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for deck, copy, x, y, noted, masked, raw in pool.map(one, jobs):
            if -998 in (x[0], y[0]):
                faulted += 1
                continue
            if noted is False:
                unnoted += 1
                print(
                    f"NO NOTE {copy} {deck}: line 2 lacks {note!r} in any form",
                    flush=True,
                )
            if x[0] != 0 or y[0] != 0:
                nonzero += 1
            if x == y:
                same += 1
                if masked:
                    n_masked += 1
                    print(f"MASKED probe cells {copy} {deck}", flush=True)
                if a.arrays:
                    n_arrays += len(x[3])
                if b"not served by this build" in x[2]:
                    refused += 1
            else:
                differ += 1
                what = (
                    "HANG(fat)"
                    if x[0] == -999
                    else "HANG(one)"
                    if y[0] == -999
                    else "rc"
                    if x[0] != y[0]
                    else "stdout"
                    if x[1] != y[1]
                    else "printout"
                    if x[2] != y[2]
                    else "arrays"
                )
                print(
                    f"DIFFER {what} {copy} {deck} (exit fat {x[0] & 0xFFFFFFFF:#x},"
                    f" one {y[0] & 0xFFFFFFFF:#x})",
                    flush=True,
                )
                if what == "printout":
                    print("\n".join(differing_lines(*raw)), flush=True)
    how = f"under SDE -{a.cpu}" if a.sde else "native"
    pick = (
        f"picked by the name {Path(a.fat).name}"
        if a.by_name
        else "picked by CPU"
        if a.auto
        else "forced"
    )
    print(
        f"{a.variant} ({pick}, {how}): {same} identical ({refused} of them the same refusal),"
        f" {differ} different, {faulted} SDE faults, {nonzero} with a nonzero exit,"
        f" {len(decks)} decks x {len(copies)} copies"
        + (f", {unnoted} without the rename note" if a.by_name else "")
        + (f", {n_arrays} array files identical" if a.arrays else "")
        + (", time lines masked" if a.mask_times else "")
        + f", {n_masked} equal only after the probe-cell mask"
    )
    return 1 if differ or faulted or unnoted or not same else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
