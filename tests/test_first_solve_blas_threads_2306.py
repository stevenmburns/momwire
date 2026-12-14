"""momwire#2306: a process's first bs2 buried solve runs SciPy's BLAS on the
requested threads, as every later solve does.

SciPy's own OpenBLAS (`libscipy_openblas`, apart from numpy's) loads with
`scipy.linalg`. A first bs2 buried solve used to reach that import through
`scipy.spatial` (`_remainder_graded.segment_touch_lists`), after the answer's
pools were sized, so the library started at its default width and ran the
first solve there; later solves were sized down to the request. The fix loads
`scipy.linalg` before `_thread_policy` sizes anything.

A test inside the pytest process cannot see it: SciPy is long loaded there.
Each case is a fresh interpreter that enters an answer's pool scope, solves
one deck of the repo's fixtures three times and, from a sampling thread,
collects every BLAS thread count in force while the FIRST solve ran. The
sampled counts must be the request alone, and the Y bits of the three solves
must agree. T=1 is left out: OpenBLAS's one-thread path rounds differently
from its threaded one (see `_thread_policy`).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "tests" / "data" / "crossing_cheb_1173" / "hub8.nec"

pytestmark = pytest.mark.skipif(
    not DECK.exists(), reason="the crossing_cheb_1173 fixtures are absent"
)

CHILD = r"""
import hashlib, json, sys, threading, time
sys.path.insert(0, sys.argv[1])
import printout_compare as pc
from momwire import _thread_policy
from threadpoolctl import threadpool_info

text = open(sys.argv[2]).read()
seen = set()
stop = False

def sample():
    while not stop:
        for info in threadpool_info():
            if info["user_api"] == "blas":
                seen.add(info["num_threads"])
        time.sleep(0.001)

out = {"y": [], "first_blas_counts": None}
with _thread_policy.answering():
    poller = threading.Thread(target=sample)
    poller.start()
    for k in range(3):
        runs = []
        pc.python_printout(text, basis="bs2", runs=runs)
        out["y"].append(hashlib.sha256(runs[-1]["y"].tobytes()).hexdigest())
        if k == 0:
            stop = True
            poller.join()
            out["first_blas_counts"] = sorted(seen)
    out["blas_after"] = _thread_policy.used("blas")
print("RESULT" + json.dumps(out))
"""


def _run(threads, cache_dir):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS")
    }
    env["MOMWIRE_THREADS"] = str(threads)
    env["MOMWIRE_SOMM_CACHE_DIR"] = str(cache_dir)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.run(
        [sys.executable, "-c", CHILD, str(ROOT / "scripts" / "core_split"), str(DECK)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )
    assert p.returncode == 0, p.stderr[-2000:]
    line = next(x for x in p.stdout.splitlines() if x.startswith("RESULT"))
    return json.loads(line[len("RESULT") :])


@pytest.mark.parametrize("threads", [2, 3])
def test_the_first_bs2_buried_solve_runs_blas_on_the_requested_threads(
    threads, tmp_path
):
    if (os.cpu_count() or 1) <= threads:
        pytest.skip("the start-up width equals the request: nothing to tell apart")
    r = _run(threads, tmp_path)
    if not r["first_blas_counts"] and r["blas_after"] is None:
        # No BLAS pool threadpoolctl can size (macOS wheels link Accelerate,
        # not OpenBLAS): there is no late-loading library to start wide, so
        # nothing to tell apart.
        pytest.skip("no threadpoolctl-visible BLAS pool on this platform")
    # Every BLAS pool in the process, sampled throughout solve 1.
    assert r["first_blas_counts"] == [threads], r
    assert r["blas_after"] == threads, r
    assert r["y"][0] == r["y"][1] == r["y"][2], r
