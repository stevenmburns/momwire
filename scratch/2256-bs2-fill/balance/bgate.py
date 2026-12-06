"""momwire#2256 lever (a): byte gates for the fill's schedules, base against
head, written to SEPARATE directories, each record naming the build it ran.

    bgate.py exe OUT EXE THREADS REUSE DECK...   # the bs2 executable
    bgate.py py  OUT SRC VARIANT THREADS REUSE DECK...  # the Python route
    bgate.py cmp A B            # two result dirs: every byte equal
    bgate.py agree EXE_DIR PY_DIR   # exe vs Python, |dZin|/|Zin| per deck

`exe`: one private short working directory per deck (/tmp/bal-mwrt-XXXX),
MOMWIRE_SOMM_CACHE=0, MOMWIRE_THREADS=THREADS, MOMWIRE_X_PAIR_REUSE=1 when
REUSE is on (every other MOMWIRE_X_* removed), MW_EXE_ARRAYS for the run's
arrays, MW_EXE_ROUTE_LOG for the route, MW_EXE_TIMES=1 for the threads the
run used (stderr only; MOMWIRE_TIMES is never set, so the printout is a byte
gate). The record carries the executable's path and sha256.

`py`: `printout_compare.python_printout` (the `momwire-nec5-bs2` launcher's
printout) with PYTHONPATH=SRC, MOMWIRE_FORCE_VARIANT, OMP_NUM_THREADS, one
process per deck; every Z handed to `_lapack.factor_and_solve` is hashed
before it is factored in place. The record carries momwire.__file__ and the
accelerator module's path and sha256.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:20]


def base_env(threads: str, reuse: str) -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("MOMWIRE_X_") and k not in ("MOMWIRE_TIMES", "PYTHONPATH")
    }
    env["MOMWIRE_SOMM_CACHE"] = "0"
    env["OPENBLAS_NUM_THREADS"] = "1"
    if reuse == "on":
        env["MOMWIRE_X_PAIR_REUSE"] = "1"
    return env


def cmd_exe(out, exe, threads, reuse, decks):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    exe_sha = sha(Path(exe).read_bytes())
    rc = 0
    with open(out / "runs.jsonl", "w") as log:
        for deck in map(Path, decks):
            work = Path(tempfile.mkdtemp(prefix="bal-mwrt-", dir="/tmp"))
            try:
                shutil.copy(deck, work / "d.nec")
                arr = work / "arr"
                arr.mkdir()
                env = base_env(threads, reuse)
                env.update(
                    MOMWIRE_THREADS=threads,
                    MW_EXE_ARRAYS=str(arr),
                    MW_EXE_ROUTE_LOG=str(work / "route"),
                    MW_EXE_TIMES="1",
                )
                p = subprocess.run(
                    [exe, "d.nec", "d.out"], cwd=work, env=env, capture_output=True
                )
                err = p.stderr.decode("latin-1")
                # MW_EXE_TIMES's line: "cxx: threads N, answer ..." (one per run)
                used = sorted(
                    {
                        ln.split("threads ")[1].split(",")[0]
                        for ln in err.splitlines()
                        if ln.startswith("cxx: threads ")
                    }
                )
                rec = dict(
                    deck=deck.stem,
                    rc=p.returncode,
                    exe=exe,
                    exe_sha=exe_sha,
                    route=(work / "route").read_text().split()[0]
                    if (work / "route").exists()
                    else None,
                    threads=threads,
                    threads_used=used,
                )
                if (work / "d.out").exists():
                    shutil.copy(work / "d.out", out / f"{deck.stem}.out")
                    rec["printout"] = sha((work / "d.out").read_bytes())
                dst = out / deck.stem
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(arr, dst)
                rec["arrays"] = {
                    q.name: sha(q.read_bytes()) for q in sorted(arr.iterdir())
                }
                if p.returncode:
                    rec["stderr"] = err[-800:]
                    rc = 1
                log.write(json.dumps(rec) + "\n")
                log.flush()
            finally:
                shutil.rmtree(work, ignore_errors=True)
    return rc


PY_ONE = r"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import momwire
from momwire import _accel, _lapack
from momwire import bspline as B
sys.path.insert(0, sys.argv[3])
import printout_compare as pc
def h(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:20]
zs = []
orig = _lapack.factor_and_solve
def fs(Z, *a, **k):
    zs.append(h(Z))
    return orig(Z, *a, **k)
_lapack.factor_and_solve = fs
runs = []
text = Path(sys.argv[1]).read_bytes().decode("latin-1")
out = pc.python_printout(text, basis="bs2", runs=runs)
d = Path(sys.argv[2])
(d.parent / (d.name + ".out")).write_bytes(out)
d.mkdir(exist_ok=True)
for k, run in enumerate(runs):
    for n, v in run.items():
        (d / f"{k}_{n}.bin").write_bytes(np.ascontiguousarray(v, dtype=np.complex128).tobytes())
acc = B._acc
f = Path(acc.__file__)
print(json.dumps(dict(momwire=momwire.__file__, variant=_accel.VARIANT, acc=str(f),
                      acc_sha=hashlib.sha256(f.read_bytes()).hexdigest()[:20],
                      printout=hashlib.sha256(out).hexdigest()[:20], z=zs,
                      arrays=[{n: h(v) for n, v in r.items()} for r in runs])))
"""


def cmd_py(out, src, variant, threads, reuse, decks):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    core_split = str(Path(src).parent / "scripts" / "core_split")
    rc = 0
    with open(out / "runs.jsonl", "w") as log:
        for deck in map(Path, decks):
            env = base_env(threads, reuse)
            env.update(
                PYTHONPATH=src, MOMWIRE_FORCE_VARIANT=variant, OMP_NUM_THREADS=threads
            )
            p = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    PY_ONE,
                    str(deck),
                    str(out / deck.stem),
                    core_split,
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            if p.returncode:
                rc = 1
                rec = dict(deck=deck.stem, rc=p.returncode, stderr=p.stderr[-1500:])
            else:
                rec = dict(
                    deck=deck.stem,
                    rc=0,
                    **json.loads(p.stdout.strip().splitlines()[-1]),
                )
            log.write(json.dumps(rec) + "\n")
            log.flush()
    return rc


def load(d):
    return {r["deck"]: r for r in map(json.loads, open(Path(d) / "runs.jsonl"))}


def cmd_cmp(a, b):
    ra, rb = load(a), load(b)
    bad = 0
    for deck in ra:
        x, y = ra[deck], rb.get(deck)
        if y is None or x.get("rc") or y.get("rc"):
            print("MISSING/ERROR", deck, x.get("rc"), y and y.get("rc"))
            bad += 1
            continue
        diff = [k for k in ("printout", "arrays", "z", "route") if x.get(k) != y.get(k)]
        # the exe's thread count: each side must have run what it was asked
        # (records written before this check existed carry an empty list)
        for side, r in (("a", x), ("b", y)):
            if r.get("threads_used") and r["threads_used"] != [r.get("threads")]:
                diff.append(f"threads-{side}:{r['threads_used']}")
        # the files themselves, beside their hashes
        pa, pb = Path(a) / f"{deck}.out", Path(b) / f"{deck}.out"
        if pa.read_bytes() != pb.read_bytes():
            diff.append("printout-file")
        for q in sorted((Path(a) / deck).glob("*")):
            if q.read_bytes() != (Path(b) / deck / q.name).read_bytes():
                diff.append("array-file:" + q.name)
        bad += bool(diff)
        if diff:
            print("DIFF", deck, diff)
    ida = {(r.get("exe_sha") or r.get("acc_sha")) for r in ra.values()}
    idb = {(r.get("exe_sha") or r.get("acc_sha")) for r in rb.values()}
    srcs = (
        {r.get("exe") or r.get("momwire") for r in ra.values()},
        {r.get("exe") or r.get("momwire") for r in rb.values()},
    )
    nz = sum(len(r.get("z", [])) for r in ra.values())
    print(
        f"{a} vs {b}: {len(ra)} decks, {bad} differ; nZ={nz}; builds {sorted(ida)} vs {sorted(idb)}"
        f"{' SAME BUILD!' if ida & idb else ''}; from {srcs[0]} vs {srcs[1]}"
    )
    return 1 if bad or (ida & idb) else 0


def cmd_agree(de, dp):
    import numpy as np

    worst = 0.0
    lines = []
    for pe in sorted(Path(de).glob("*.out")):
        stem = pe.stem
        ae, ap = Path(de) / stem, Path(dp) / stem
        files_e = sorted(ae.glob("*v_applied*"))
        if not files_e or not (ap / "0_v_applied.bin").exists():
            lines.append(f"{stem}: no arrays")
            continue

        def zin(d):
            v = np.fromfile(d / "0_v_applied.bin", dtype=np.complex128)
            i = np.fromfile(d / "0_i_source.bin", dtype=np.complex128)
            return v[0] / i[0]

        za, zb = zin(ae), zin(ap)
        dz = abs(za - zb) / abs(za)
        worst = max(worst, dz)
        lines.append(f"{stem} {dz:.3g}")
    print("\n".join(lines))
    print(f"worst |dZin|/|Zin| {worst:.3g}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "exe":
        sys.exit(cmd_exe(a[1], a[2], a[3], a[4], a[5:]))
    if a[0] == "py":
        sys.exit(cmd_py(a[1], a[2], a[3], a[4], a[5], a[6:]))
    if a[0] == "cmp":
        sys.exit(cmd_cmp(a[1], a[2]))
    if a[0] == "agree":
        cmd_agree(a[1], a[2])
