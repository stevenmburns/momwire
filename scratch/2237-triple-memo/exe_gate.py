"""momwire#2237 step 6 in C++: the bs2 executable against itself and against
the Python route, on the decks `exe_decks.py` writes (invented decks only).

    exe_gate.py run RESULTS TAG EXE MODE DECK...   # one executable, on|off
    exe_gate.py py RESULTS MODE DECK...            # the Python route, on|off
    exe_gate.py cmp RESULTS TAG_A/MODE TAG_B/MODE [--skip-line2]

`run` (GATE_TIMES=1: MOMWIRE_TIMES too, whose stage lines the printout
then carries, so a timing run is never a byte gate) answers each deck with the executable in a private short working
directory (`/tmp/mwrt-XXXX`), MW_EXE_ARRAYS set, MOMWIRE_SOMM_CACHE=0, the
switch set to 1 (on) or removed (off) -- MOMWIRE_X_PAIR_REUSE since the fold
(2026-12-05), or GATE_ENV's variable (MOMWIRE_X_CROSS_TRIPLE_REUSE for a
checkout before it): the
printout, the run's arrays, the exit status, stderr and the wall time
(RESULTS/TAG/MODE/). `py` is `printout_compare.python_printout` (what the
`momwire-nec5-bs2` launcher writes) with its arrays, one process per deck.
`py` also writes the Python fill's keyed counters (`_crossing_fill._ROUTES`'
keyed_main_splits / keyed_declined) to RESULTS/python/MODE/counters.jsonl;
`run` keeps the executable's MW_EXE_TIMES lines in its stderr record.
`cmp` holds two of them to each other: the printout bytes (line 2 apart with
`--skip-line2`, the switch's stamp) and every array's bytes, and reports
|dZin| / |Zin| per deck, Zin = v_applied[0] / i_source[0] of each run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV = os.environ.get("GATE_ENV", "MOMWIRE_X_PAIR_REUSE")
# GATE_PY_TAG: the python results' directory name (python by default; e.g.
# pysse2 for a run under MOMWIRE_FORCE_VARIANT=sse2)
PY_TAG = os.environ.get("GATE_PY_TAG", "python")
ARRAYS = ("y", "coeffs", "v_applied", "v_gap", "i_port", "i_source")


def _env(mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOMWIRE_X_")}
    env["MOMWIRE_SOMM_CACHE"] = "0"
    if mode == "on":
        env[ENV] = "1"
    return env


def cmd_run(results, tag, exe, mode, decks):
    out = Path(results) / tag / mode
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.jsonl", "a") as log:
        for deck in map(Path, decks):
            work = Path(tempfile.mkdtemp(prefix="mwrt-", dir="/tmp"))
            try:
                shutil.copy(deck, work / deck.name)
                arrays = out / deck.stem
                shutil.rmtree(arrays, ignore_errors=True)
                arrays.mkdir()
                env = _env(mode)
                env["MW_EXE_ARRAYS"] = str(arrays)
                env["MW_EXE_TIMES"] = "1"
                if os.environ.get("GATE_TIMES") == "1":
                    # the stage times, which the printout then carries too:
                    # timing runs only, never a byte gate's
                    env["MOMWIRE_TIMES"] = "1"
                t0 = time.perf_counter()
                r = subprocess.run(
                    [exe, deck.name, "out.txt"],
                    cwd=work,
                    env=env,
                    capture_output=True,
                    check=False,
                )
                wall = time.perf_counter() - t0
                printout = work / "out.txt"
                if printout.exists():
                    shutil.copy(printout, out / f"{deck.stem}.out")
                rec = dict(
                    deck=deck.stem,
                    tag=tag,
                    mode=mode,
                    rc=r.returncode,
                    wall_s=round(wall, 3),
                    stderr=r.stderr.decode("latin-1")[-2000:],
                )
                log.write(json.dumps(rec) + "\n")
                print(
                    f"{tag} {mode} {deck.stem} rc={r.returncode} {wall:.2f} s",
                    flush=True,
                )
            finally:
                shutil.rmtree(work, ignore_errors=True)


def cmd_py(results, mode, decks):
    out = Path(results) / PY_TAG / mode
    out.mkdir(parents=True, exist_ok=True)
    for deck in map(Path, decks):
        arrays = out / deck.stem
        shutil.rmtree(arrays, ignore_errors=True)
        arrays.mkdir()
        code = (
            "import sys; sys.path.insert(0, sys.argv[3]);"
            "import numpy as np, printout_compare as pc;"
            "from pathlib import Path;"
            "runs = [];"
            "text = Path(sys.argv[1]).read_bytes().decode('latin-1');"
            "Path(sys.argv[2] + '.out').write_bytes(pc.python_printout(text, basis='bs2', runs=runs));"
            "[Path(sys.argv[2], f'{k}_{n}.bin').write_bytes(np.ascontiguousarray(v, dtype=np.complex128).tobytes())"
            " for k, run in enumerate(runs) for n, v in run.items()];"
            "from momwire import _crossing_fill as cf, _accel;"
            "import json;"
            "print(json.dumps(dict(deck=Path(sys.argv[1]).stem, variant=_accel.VARIANT,"
            " keyed=cf._ROUTES['keyed_main_splits'], declined=cf._ROUTES['keyed_declined'])),"
            " file=open(Path(sys.argv[2]).parent / 'counters.jsonl', 'a'))"
        )
        t0 = time.perf_counter()
        r = subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                str(deck),
                str(arrays),
                str(ROOT / "scripts" / "core_split"),
            ],
            env=_env(mode),
            capture_output=True,
            check=False,
        )
        print(
            f"python {mode} {deck.stem} rc={r.returncode} {time.perf_counter() - t0:.2f} s",
            flush=True,
        )
        if r.returncode:
            print(r.stderr.decode()[-2000:])


def _zin(d):
    v = np.fromfile(d / "0_v_applied.bin", dtype=np.complex128)
    i = np.fromfile(d / "0_i_source.bin", dtype=np.complex128)
    return v[0] / i[0]


def cmd_cmp(results, a, b, skip_line2):
    da, db = Path(results) / a, Path(results) / b
    worst = 0.0
    bad = 0
    for pa in sorted(da.glob("*.out")):
        pb = db / pa.name
        ta, tb = pa.read_bytes(), pb.read_bytes() if pb.exists() else b""
        if skip_line2:
            la, lb = ta.split(b"\n"), tb.split(b"\n")
            same_text = len(la) == len(lb) and all(
                x == y for k, (x, y) in enumerate(zip(la, lb, strict=True)) if k != 1
            )
        else:
            same_text = ta == tb
        stem = pa.stem
        arr_a, arr_b = da / stem, db / stem
        names = sorted(
            p.name for p in arr_a.glob("*.bin") if p.name != "host_calls.json"
        )
        same_arr = bool(names) and all(
            (arr_b / n).exists()
            and (arr_a / n).read_bytes() == (arr_b / n).read_bytes()
            for n in names
        )
        dzin = float("nan")
        if (arr_a / "0_v_applied.bin").exists() and (
            arr_b / "0_v_applied.bin"
        ).exists():
            za, zb = _zin(arr_a), _zin(arr_b)
            dzin = abs(za - zb) / abs(za)
            worst = max(worst, dzin)
        line2 = ta.split(b"\n")[1].decode("latin-1").rstrip()
        ok = same_text and same_arr
        bad += not ok
        print(
            f"{stem:22s} printout {'SAME' if same_text else 'DIFF'}  arrays "
            f"{'SAME' if same_arr else 'DIFF'} ({len(names)})  |dZin|/|Zin| {dzin:.3g}"
            f"   line2[{a}]: {line2.strip()}"
        )
    n = len(list(da.glob("*.out")))
    if n == 0:
        # An empty side compares nothing: say so, never "0 differ".
        print(f"{a} vs {b}: NO PRINTOUTS under {da}")
        return 2
    print(f"{a} vs {b}: {n} decks, {bad} differ; worst |dZin|/|Zin| {worst:.3g}")
    return 1 if bad else 0


def main():
    argv = sys.argv[1:]
    if argv[0] == "run":
        cmd_run(argv[1], argv[2], argv[3], argv[4], argv[5:])
    elif argv[0] == "py":
        cmd_py(argv[1], argv[2], argv[3:])
    elif argv[0] == "cmp":
        skip = "--skip-line2" in argv
        rest = [x for x in argv[1:] if x != "--skip-line2"]
        sys.exit(cmd_cmp(rest[0], rest[1], rest[2], skip))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
