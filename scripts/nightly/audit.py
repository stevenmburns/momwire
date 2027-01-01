"""One cell of the Skylake nightly's exe == Python audit.

    python audit.py --tree MW --exes EXES_DIR --cell avx2-T1 --out OUT.jsonl \\
        [--only ONLY.txt] [--local-corpus FILE] [--save-printouts DIR] [--workers W]

Every deck of the corpus (corpus.txt beside this file, plus an optional local
list) is answered by each of the four no-Python executables that serve its
dialect and by the Python route those executables replay, in this process's
workers (`_shell.render_files`, written as `_shell.printout_bytes` writes it):

    nec5-bs2          momwire-nec5-bs2-standalone          basis bs2,        NEC-5
    nec5-razor2p      momwire-nec5-razor2p-standalone      basis razor2p,    NEC-5
    nec42-bs2         momwire-nec42-bs2-standalone         basis bs2,        NEC-4.2
    nec42-sinusoidal  momwire-nec42-sinusoidal-standalone  basis sinusoidal, NEC-4.2

(the CMake target names, long form since momwire#1831, dash-free since
momwire#2091). A bisect probes trees older than either rename: there the
target is whatever the tree's CMake builds (`--exe-target`, from
nightly.standalone_target) and the basis is the tree's spelling of it
(`tree_basis`).

A cell is a variant and a thread count, `<avx2|sse2>-T<n>`: the executables
built for that variant, Python's accelerator forced to it
(MOMWIRE_FORCE_VARIANT), and MOMWIRE_THREADS = OMP_NUM_THREADS =
OPENBLAS_NUM_THREADS = n on both sides.

`<avx2|sse2>-T<n>-threads` is the same cell with MW_EXE_COPY=threads on the
executable's side: a one-thread cell then runs the OpenMP copy of the route
(`rt_threads`) instead of the serial one (`rt_serial`), which a one-thread
cell otherwise always takes (`momwire_razor2p.cpp`). The route log names the
copy that ran (`cxx:serial` / `cxx:threads`), so triage can tell a threaded
cell that measured nothing; against the plain cell of the same night it is
the threaded copy == serial copy gate (PA3(a)).

The two printouts must be byte-identical once the NEC-4.2 slot's two measured
time lines are masked. A deck the executable DECLINES (its route log says
`refused:<why>`) is recorded, not failed, but Python is still asked: an
executable that declines what Python serves is a finding (triage.py).

One JSON line per (executable, deck), flushed as it lands. A local-corpus
deck is labelled `local#<n>` (its line in the local list) and its path is kept
only in `local_path`, which nothing posted ever reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent

# name -> (CMake MW_EXE_BASIS, the target it builds, the Python basis, dialect)
EXES = {
    "nec5-bs2": (
        "bspline_nec5",
        "momwire-nec5-bs2-standalone",
        "bs2",
        "nec5",
    ),
    "nec5-razor2p": (
        "razor2p",
        "momwire-nec5-razor2p-standalone",
        "razor2p",
        "nec5",
    ),
    "nec42-bs2": (
        "bspline_nec42",
        "momwire-nec42-bs2-standalone",
        "bs2",
        "nec42",
    ),
    "nec42-sinusoidal": (
        "sin42",
        "momwire-nec42-sinusoidal-standalone",
        "sinusoidal",
        "nec42",
    ),
}
# The B-spline executables at their other degrees (momwire#1782): the same two
# files, told the degree by MOMWIRE_BSPLINE_BASIS. Asked for by name
# (`--exe-names nec5-bs1,...`), never in a night's run: each costs what its
# bs2 row does.
DEGREES = {
    f"{dialect}-{basis}": (*EXES[f"{dialect}-bs2"][:2], basis, dialect)
    for dialect in ("nec5", "nec42")
    for basis in ("bs1", "bs3")
}
ROWS = {**EXES, **DEGREES}
DECK_SUFFIXES = (".nec", ".deck")
TIMEOUT_S = 900
ERR = b"NEC ERROR - "

# Each basis's spelling before momwire#2091 (6cc665d3): the inverse of
# momwire._basis_names.BASIS_ALIASES, restated because a tree that needs it has
# no such module (tests/test_skylake_nightly.py pins the two equal). A bisect
# that passed `bs2` to such a tree got "unknown basis 'bs2'" from every probe
# and read the refusal as the finding reproducing (the 2026-11-22/23 nights).
LEGACY_BASIS = {
    "bs2": "bspline",
    "bs1": "bspline-d1",
    "sg": "sinusoidal-galerkin",
    "razor2p": "razor-2p",
}


def tree_basis(basis: str, renamed: bool) -> str:
    """`basis` as a tree spells it: unchanged on a tree that has the
    dash-free names (`renamed`), its pre-#2091 spelling otherwise."""
    return basis if renamed else LEGACY_BASIS.get(basis, basis)


def unrunnable(printout: bytes, basis: str) -> str | None:
    """Why a Python printout measured the harness, not the tree: the tree
    refused the basis NAME it was given. None for any other printout."""
    needle = f"unknown basis {basis!r}".encode()
    return needle.decode() if needle in printout else None


# The NEC-4.2 slot's two measured times (run_audit_nec42.py's mask): their
# numbers only, by exact line pattern, and the count of masked lines kept.
FILL = re.compile(rb"^( {24}FILL=)[ 0-9.]{9}( SEC\.,  FACTOR=)[ 0-9.]{9}( SEC\.)$")
RUN_TIME = re.compile(rb"^( RUN TIME =)[ 0-9.]{10}$")


def parse_cell(cell: str) -> tuple[str, int, str]:
    """(variant, threads, copy): copy is "threads" for a `-threads` cell
    (MW_EXE_COPY=threads), else "policy" (the executable's own choice)."""
    m = re.fullmatch(r"(avx2|sse2)-T(\d+)(-threads)?", cell)
    if not m:
        raise SystemExit(f"cell {cell!r} is not <avx2|sse2>-T<n>[-threads]")
    return m.group(1), int(m.group(2)), "threads" if m.group(3) else "policy"


def mask(printout: bytes) -> tuple[bytes, int]:
    out, n = [], 0
    for line in printout.split(b"\r\n"):
        m = FILL.match(line)
        if m:
            out.append(m.group(1) + b"<t>" + m.group(2) + b"<t>" + m.group(3))
            n += 1
            continue
        m = RUN_TIME.match(line)
        if m:
            out.append(m.group(1) + b"<t>")
            n += 1
            continue
        out.append(line)
    return b"\r\n".join(out), n


def outcome(printout: bytes) -> str:
    if not printout:
        return "empty"
    return "refused" if ERR in printout else "served"


def first_difference(py: bytes, exe: bytes) -> int:
    a, b = py.split(b"\r\n"), exe.split(b"\r\n")
    for k, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return k + 1
    return min(len(a), len(b)) + 1


def read_corpus(
    tree: Path, local: Path | None, *, skip_missing: bool = False
) -> list[dict]:
    """[{label, path, dialects, group}] for the committed manifest (in-repo
    decks, labelled by their repo path) and the optional local list.

    The manifest is tonight's, the tree may be older: the bisect probe checks
    out an earlier commit, which need not hold a fixture directory added since.
    `skip_missing` skips such a directory instead of exiting; the nightly's
    own run keeps the exit, so a typo in corpus.txt still stops it."""
    decks = []
    for ln in (HERE / "corpus.txt").read_text().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if not ln:
            continue
        dialects, rel = ln.split()
        d = tree / rel
        if not d.is_dir():
            if skip_missing:
                continue
            raise SystemExit(f"corpus.txt: {rel} is not a directory in {tree}")
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in DECK_SUFFIXES:
                decks.append(
                    dict(
                        label=f"{rel}/{p.name}",
                        path=str(p),
                        dialects=dialects.split(","),
                        group=rel,
                    )
                )
    if local and local.is_file():
        n = 0
        for ln in local.read_text().splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            dialects, path = ln.split("\t", 1)
            n += 1
            decks.append(
                dict(
                    label=f"local#{n}",
                    path=path,
                    dialects=dialects.split(","),
                    group="local",
                    local=True,
                )
            )
    return decks


# ------------------------------------------------------------------ worker
_VARIANT = None
_SAVE = None


def _init(save):
    global _VARIANT, _SAVE
    import momwire._accel as accel

    _VARIANT = accel.VARIANT
    _SAVE = save


class _Alarm(Exception):
    pass


def _alarm(*_):
    raise _Alarm


def _renamed() -> bool:
    """Whether the momwire this process imports has the dash-free names."""
    try:
        from momwire._basis_names import canonical_basis  # noqa: F401
    except ImportError:
        return False
    return True


def _python(text: str, basis: str, dialect: str) -> tuple[bytes, str | None]:
    try:
        from momwire.dropin.nec5 import _shell
    except ImportError:
        # A commit before momwire#1831 (11-07), which a bisect probes: the
        # NEC-5 launcher's shell was momwire.eznec's.
        from momwire.eznec import _shell
    basis = tree_basis(basis, _renamed())
    kw = dict(basis=basis) if dialect == "nec5" else dict(basis=basis, dialect="nec4")
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TIMEOUT_S)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out = _shell.render_files(text, **kw)[0]
            except _Alarm:
                raise
            except Exception as exc:  # noqa: BLE001 - the launcher's own last line of defence
                out = _shell.seam_failure(text, exc, **kw)[0]
        return _shell.printout_bytes(out), None
    except _Alarm:
        return b"", "timeout"
    except Exception as exc:  # noqa: BLE001 - recorded; the audit goes on
        return b"", f"{type(exc).__name__}: {exc}"[:300]
    finally:
        signal.alarm(0)


def one(job: dict) -> dict:
    exe_name, deck, exe = job["exe"], job["deck"], job["exe_path"]
    _, _, basis, dialect = ROWS[exe_name]
    rec = {"exe": exe_name, "deck": deck["label"], "group": deck["group"]}
    if deck.get("local"):
        rec["local_path"] = deck["path"]
    rec["py_variant"] = _VARIANT
    with tempfile.TemporaryDirectory() as t:
        route, out = Path(t) / "route", Path(t) / "exe.out"
        env = dict(os.environ, MW_EXE_ROUTE_LOG=str(route))
        if exe_name in DEGREES:
            env["MOMWIRE_BSPLINE_BASIS"] = basis
        t0 = time.perf_counter()
        try:
            p = subprocess.run(
                [exe, deck["path"], str(out)],
                env=env,
                capture_output=True,
                timeout=TIMEOUT_S,
            )
            rec["exe_rc"] = p.returncode
            rec["route"] = (
                route.read_text().split(" ", 1)[0].strip() if route.exists() else "none"
            )
            exe_bytes = out.read_bytes() if out.exists() else b""
        except subprocess.TimeoutExpired:
            rec["route"], exe_bytes = "timeout", b""
        rec["exe_s"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    py_bytes, err = _python(
        Path(deck["path"]).read_bytes().decode("latin-1"), basis, dialect
    )
    rec["py_s"] = round(time.perf_counter() - t0, 3)
    if err:
        rec["py_error"] = err
    why = unrunnable(py_bytes, tree_basis(basis, _renamed()))
    if why:
        rec["py_unrunnable"] = why  # triage: a harness finding; a probe: untested
    exe_m, rec["exe_masked"] = mask(exe_bytes)
    py_m, rec["py_masked"] = mask(py_bytes)
    rec["exe_outcome"], rec["py_outcome"] = outcome(exe_bytes), outcome(py_bytes)
    rec["exe_sha"] = hashlib.sha256(exe_m).hexdigest()
    rec["py_sha"] = hashlib.sha256(py_m).hexdigest()
    rec["identical"] = exe_bytes == py_bytes
    rec["identical_masked"] = (
        exe_m == py_m and rec["exe_masked"] == rec["py_masked"] and bool(py_bytes)
    )
    if not rec["identical_masked"] and exe_bytes and py_bytes:
        rec["diff_line"] = first_difference(py_m, exe_m)
    if _SAVE:
        key = hashlib.sha1(f"{exe_name}|{deck['label']}".encode()).hexdigest()[:16]
        rec["key"] = key
        Path(_SAVE, f"{key}.py").write_bytes(py_m)
        if not rec["identical_masked"] and exe_bytes:
            Path(_SAVE, f"{key}.exe").write_bytes(exe_m)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tree", required=True, type=Path, help="the momwire checkout")
    ap.add_argument("--exes", required=True, type=Path, help="exe build root")
    ap.add_argument("--cell", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", type=Path, help='lines "<exe>\\t<deck label>"')
    ap.add_argument("--exe-names", default=",".join(EXES))
    ap.add_argument(
        "--exe-target",
        action="append",
        default=[],
        metavar="NAME=TARGET",
        help="the file an older tree's CMake builds for NAME (a bisect probe)",
    )
    ap.add_argument("--local-corpus", type=Path)
    ap.add_argument("--save-printouts", type=Path)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    variant, threads, copy = parse_cell(a.cell)

    # The environment every child reads (numpy is never imported here).
    sys.path.insert(0, str(a.tree / "src"))
    import momwire_serve_client

    momwire_serve_client.pin_cpu_env()
    n = str(threads)
    os.environ.update(
        MOMWIRE_THREADS=n,
        OMP_NUM_THREADS=n,
        OPENBLAS_NUM_THREADS=n,
        MOMWIRE_BELOW_ANCHORS="off",
        MOMWIRE_FORCE_VARIANT=variant,
        PYTHONWARNINGS="ignore",
    )
    if copy == "threads":
        os.environ["MW_EXE_COPY"] = "threads"  # read by the executable only
    else:
        os.environ.pop("MW_EXE_COPY", None)

    only = None
    if a.only:
        only = {
            tuple(ln.split("\t", 1))
            for ln in a.only.read_text().splitlines()
            if ln.strip()
        }
    decks = read_corpus(a.tree.resolve(), a.local_corpus, skip_missing=only is not None)
    jobs = []
    targets = dict(t.split("=", 1) for t in a.exe_target)
    for name in a.exe_names.split(","):
        cmake_basis, target, _, dialect = ROWS[name]
        target = targets.get(name, target)
        exe = a.exes / f"{cmake_basis}-{variant}" / target
        if not exe.is_file():
            raise SystemExit(f"no executable {exe}")
        for d in decks:
            if dialect in d["dialects"] and (
                only is None or (name, d["label"]) in only
            ):
                jobs.append(dict(exe=name, deck=d, exe_path=str(exe)))
    workers = a.workers or max(1, (os.cpu_count() or 8) // threads)
    if a.save_printouts:
        a.save_printouts.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"{a.cell}: {len(jobs)} jobs, {workers} workers", flush=True)
    with (
        Pool(
            workers,
            initializer=_init,
            initargs=(a.save_printouts,),
            maxtasksperchild=40,
        ) as pool,
        a.out.open("w") as f,
    ):
        for k, rec in enumerate(pool.imap_unordered(one, jobs), 1):
            rec["cell"] = a.cell
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print(f"{a.cell}: done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
