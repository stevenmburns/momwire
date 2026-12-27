"""momwire#2494 (bend_exact_kernel): the bs2 executables against their Python launchers
with MOMWIRE_X_BEND_EXACT_KERNEL=1. Wall clock, paired and alternated, medians.

    python perf2494.py --nec5 EXE --nec42 EXE --runs 5 --threads 1,4 DECK...

The launcher runs warm: one untimed call per deck starts its resident server
in a private runtime dir (stopped at the end, by literal pid), so a timed
launcher call is a solve plus a request, against the executable's whole
process. Each deck's first exe and launcher printouts are compared under the
time mask (column `equal`) before a time is believed. The launchers are the
ones beside this interpreter.

--sweep N times a frequency sweep instead: each deck's FR card becomes N
frequencies from its own in 1 % steps, on a fresh radius each run (so the
server's plan cache does not carry between runs, and its per-k moment cache
cannot, the k being new). Three columns: the executable on the swept deck
(one process, the plan built once per front), the launcher on the same deck
(one call), and the launcher called once per frequency on a one-frequency
deck, as EZNEC's drop-in calls it (the plan reused from the first call of
the run, as the server keeps it). `equal` compares the first two.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FILL = re.compile(
    rb"^( {24}FILL=)[ 0-9.]{9}( SEC\.,  FACTOR=)[ 0-9.]{9}( SEC\.)\r?$", re.M
)
RUN = re.compile(rb"^( RUN TIME =)[ 0-9.]{10}\r?$", re.M)


def mask(b: bytes) -> bytes:
    # a certification executable (level 9) stamps the feature past its reach;
    # the drop-in (level 4) is inside it
    b = b.replace(
        b"+bend_exact_kernel uncertified on this platform", b"+bend_exact_kernel"
    )
    return RUN.sub(rb"\1<t>", FILL.sub(rb"\1<t>\2<t>\3", b))


def fresh(deck: Path, i: int, w: Path) -> Path:
    """`deck` with every wire radius scaled by 1 + (i + 2) * 1e-9: a geometry
    the resident server has not planned (`_bend_exact_kernel_bs2.plan_for`
    keeps the last plans and their moments), so a timed launcher call does
    the bend work the executable does. The printout's five figures do not
    see the change; the equality column still compares the two runs."""
    out = []
    for line in deck.read_text(encoding="latin-1").splitlines():
        if line[:2] in ("GW", "GA"):
            head, sep, last = line.rstrip().rpartition("," if "," in line else " ")
            line = f"{head}{sep}{float(last) * (1 + (i + 2) * 1e-9)!r}"
        out.append(line)
    path = w / f"fresh{i}.nec"
    path.write_text("\n".join(out) + "\n", encoding="latin-1")
    return path


FR = re.compile(r"^FR[ ,]", re.M)


def with_fr(text: str, fields: str) -> str:
    """`text` with its FR card's fields replaced."""
    out = []
    for line in text.splitlines():
        out.append(f"FR {fields}" if FR.match(line) else line)
    return "\n".join(out) + "\n"


def frequency(text: str) -> float:
    for line in text.splitlines():
        if FR.match(line):
            return float(re.split(r"[ ,]+", line.strip())[5])
    raise SystemExit("no FR card")


def sweep_decks(deck: Path, i: int, w: Path, freqs: list[float]):
    """Run i's decks: the swept one and one per frequency, on a fresh radius."""
    base = fresh(deck, i, w).read_text(encoding="latin-1")
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 0.0
    swept = w / f"sweep{i}.nec"
    swept.write_text(
        with_fr(base, f"0 {len(freqs)} 0 0 {freqs[0]!r} {df!r}"), encoding="latin-1"
    )
    ones = []
    for k, f in enumerate(freqs):
        d = w / f"one{i}_{k}.nec"
        d.write_text(with_fr(base, f"0 1 0 0 {f!r} 0"), encoding="latin-1")
        ones.append(d)
    return swept, ones


def sweep_job(tag, i, exe, launcher, swept, ones, w, env) -> float:
    if tag == "e":
        return run(exe, swept, w / f"e{i}.out", env)
    if tag == "p":
        return run(launcher, swept, w / f"p{i}.out", env)
    return sum(run(launcher, d, w / f"n{i}_{k}.out", env) for k, d in enumerate(ones))


def sweep(a, pairs) -> None:
    n = a.sweep
    print(
        f"host {os.uname().nodename}  runs {a.runs}  sweep {n}  python {sys.executable}"
    )
    print(
        f"{'engine':10} {'deck':18} {'thr':>3} {'exe s':>8} {'py 1 s':>8} "
        f"{'py N s':>8} {'1/exe':>6} {'N/exe':>6}  equal"
    )
    for threads in [int(t) for t in a.threads.split(",")]:
        for name, exe, launcher in pairs:
            rt = tempfile.mkdtemp(prefix="mw-perf2494-")
            env = {
                k: v for k, v in os.environ.items() if not k.startswith("MOMWIRE_X_")
            }
            env.update(
                MOMWIRE_X_BEND_EXACT_KERNEL=a.state,
                MOMWIRE_THREADS=str(threads),
                OPENBLAS_NUM_THREADS=str(threads),
                OMP_NUM_THREADS=str(threads),
                MOMWIRE_PORTAL_RUNTIME_DIR=rt,
                MOMWIRE_BELOW_ANCHORS="off",
            )
            try:
                for deck in a.decks:
                    w = Path(tempfile.mkdtemp(prefix="mw-perf2494-out-"))
                    f0 = frequency(deck.read_text(encoding="latin-1"))
                    freqs = [f0 + k * 0.01 * f0 for k in range(n)]
                    swept, ones = sweep_decks(deck, -1, w, freqs)
                    run(launcher, swept, w / "warm.out", env)
                    run(exe, swept, w / "warm_exe.out", env)
                    times: dict[str, list[float]] = {"e": [], "p": [], "n": []}
                    for i in range(a.runs):
                        swept, ones = sweep_decks(deck, i, w, freqs)
                        order = ["e", "p", "n"] if i % 2 == 0 else ["n", "p", "e"]
                        for tag in order:
                            times[tag].append(
                                sweep_job(tag, i, exe, launcher, swept, ones, w, env)
                            )
                    same = mask((w / "e0.out").read_bytes()) == mask(
                        (w / "p0.out").read_bytes()
                    )
                    me, m1, mn = (statistics.median(times[t]) for t in "epn")
                    print(
                        f"{name:10} {deck.stem[:18]:18} {threads:3d} {me:8.3f} "
                        f"{m1:8.3f} {mn:8.3f} {m1 / me:6.2f} {mn / me:6.2f}  {same}",
                        flush=True,
                    )
                    shutil.rmtree(w)
            finally:
                stop_servers(rt)
                shutil.rmtree(rt, ignore_errors=True)


def run(prog: str, deck: Path, out: Path, env: dict) -> float:
    t = time.perf_counter()
    r = subprocess.run(
        [prog, str(deck), str(out)], env=env, capture_output=True, check=False
    )
    dt = time.perf_counter() - t
    if r.returncode != 0:
        err = r.stderr.decode(errors="replace")
        raise SystemExit(f"{prog} {deck}: exit {r.returncode}\n{err}")
    return dt


def stop_servers(rt: str) -> None:
    """Stop the warm servers this run started: the processes whose own
    environment names its private runtime dir, by literal pid."""
    me = os.getpid()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            env = (d / "environ").read_bytes()
        except OSError:
            continue
        if f"MOMWIRE_PORTAL_RUNTIME_DIR={rt}".encode() in env.split(b"\0"):
            try:
                os.kill(int(d.name), signal.SIGTERM)
            except OSError:
                pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nec5", help="a nec5-bs2 executable")
    ap.add_argument("--nec42", help="a nec42-bs2 executable")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", default="1,4")
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="a new radius each run, past the server's plan cache",
    )
    ap.add_argument("--sweep", type=int, default=0, help="N frequencies a deck")
    ap.add_argument("--state", default="1", help="MOMWIRE_X_BEND_EXACT_KERNEL")
    ap.add_argument("decks", nargs="+", type=Path)
    a = ap.parse_args()
    bindir = Path(sys.executable).parent
    pairs = []
    if a.nec5:
        pairs.append(("nec5-bs2", a.nec5, str(bindir / "momwire-nec5-bs2")))
    if a.nec42:
        pairs.append(("nec42-bs2", a.nec42, str(bindir / "momwire-nec42")))
    if a.sweep:
        sweep(a, pairs)
        return
    print(f"host {os.uname().nodename}  runs {a.runs}  python {sys.executable}")
    print(
        f"{'engine':10} {'deck':18} {'thr':>3} {'exe s':>8} {'py s':>8} {'py/exe':>7}  equal"
    )
    for threads in [int(t) for t in a.threads.split(",")]:
        for name, exe, launcher in pairs:
            rt = tempfile.mkdtemp(prefix="mw-perf2494-")
            env = {
                k: v for k, v in os.environ.items() if not k.startswith("MOMWIRE_X_")
            }
            env.update(
                MOMWIRE_X_BEND_EXACT_KERNEL=a.state,
                MOMWIRE_THREADS=str(threads),
                OPENBLAS_NUM_THREADS=str(threads),
                OMP_NUM_THREADS=str(threads),
                MOMWIRE_PORTAL_RUNTIME_DIR=rt,
                MOMWIRE_BELOW_ANCHORS="off",
            )
            try:
                for deck in a.decks:
                    w = Path(tempfile.mkdtemp(prefix="mw-perf2494-out-"))
                    warm = fresh(deck, -1, w) if a.fresh else deck
                    run(launcher, warm, w / "warm.out", env)
                    run(exe, warm, w / "warm_exe.out", env)
                    te: list[float] = []
                    tp: list[float] = []
                    for i in range(a.runs):
                        order = [(exe, te, "e"), (launcher, tp, "p")]
                        if i % 2:
                            order.reverse()
                        d = fresh(deck, i, w) if a.fresh else deck
                        for prog, acc, tag in order:
                            acc.append(run(prog, d, w / f"{tag}{i}.out", env))
                    same = mask((w / "e0.out").read_bytes()) == mask(
                        (w / "p0.out").read_bytes()
                    )
                    me, mp = statistics.median(te), statistics.median(tp)
                    print(
                        f"{name:10} {deck.stem[:18]:18} {threads:3d} {me:8.3f} "
                        f"{mp:8.3f} {mp / me:7.2f}  {same}",
                        flush=True,
                    )
                    shutil.rmtree(w)
            finally:
                stop_servers(rt)
                shutil.rmtree(rt, ignore_errors=True)


if __name__ == "__main__":
    main()
