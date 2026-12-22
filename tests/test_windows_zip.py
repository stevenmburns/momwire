"""The MSVC Windows zip's tree (momwire#2090, scripts/windows_fat/check_zip.py).

No executable is built here: the gate's rules are held on synthetic trees.
The Windows runner runs the same gate on the staged folder and on the zip
(standalone.yml `windows-nopython`).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "standalone.yml"

_spec = importlib.util.spec_from_file_location(
    "check_zip", ROOT / "scripts" / "windows_fat" / "check_zip.py"
)
CZ = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("check_zip", CZ)
_spec.loader.exec_module(CZ)


T = CZ.TOP
UCRT = [
    "ucrtbase.dll",
    "api-ms-win-crt-math-l1-1-0.dll",
    "api-ms-win-core-file-l1-1-0.dll",
]
GOOD = sorted(
    set(CZ.expected_programs())
    | {f"{T}/{d}" for d in CZ.DLLS}
    | {f"{T}/win7/{d}" for d in CZ.DLLS}
    | {f"{T}/win7/{u}" for u in UCRT}
    | {f"{T}/README.txt"}
)


def test_the_programs_are_the_fat_pair_and_the_old_names():
    progs = CZ.expected_programs()
    assert sorted(p for p in progs if p == progs[p]) == [
        f"{T}/momwire-nec5-bs2.exe",
        f"{T}/momwire-nec5-razor2p.exe",
    ]
    # the 0.96.0 zip's six programs, each now a copy of its basis's fat one
    for b in ("razor2p", "bs2"):
        for name in (
            f"{T}/momwire-nec5-{b}-avx2.exe",
            f"{T}/momwire-nec5-{b}-sse2.exe",
            f"{T}/win7/momwire-nec5-{b}.exe",
        ):
            assert progs[name] == f"{T}/momwire-nec5-{b}.exe"
    assert len(progs) == 8


def test_the_expected_tree_passes():
    assert CZ.tree_problems(GOOD) == []


@pytest.mark.parametrize(
    "extra",
    [
        f"{T}/win7/momwire-nec5-razor2p-avx2.exe",  # never shipped there
        f"{T}/win7/momwire-nec5-bs2-sse2.exe",  # the old names stay out of win7
        f"{T}/momwire-nec5-razor-2p-avx2.exe",
        f"{T}/api-ms-win-crt-math-l1-1-0.dll",  # the UCRT is win7's alone
        f"{T}/ucrtbase.dll",
        "stray.txt",
    ],
)
def test_a_stray_file_fails(extra):
    assert CZ.tree_problems([*GOOD, extra]) == [f"unexpected {extra}"]


@pytest.mark.parametrize(
    "missing",
    [
        f"{T}/momwire-nec5-bs2.exe",
        f"{T}/momwire-nec5-razor2p-sse2.exe",
        f"{T}/win7/momwire-nec5-bs2.exe",
        f"{T}/win7/libscipy_openblas.dll",
        f"{T}/win7/ucrtbase.dll",
        f"{T}/README.txt",
    ],
)
def test_a_missing_file_fails(missing):
    assert CZ.tree_problems([n for n in GOOD if n != missing]) == [f"missing {missing}"]


def _stage(root: Path) -> None:
    for name in GOOD:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(name.encode())
    for name, fat in CZ.expected_programs().items():
        (root / name).write_bytes(f"fat {fat}".encode())


def test_copies_of_the_fat_programs_pass(tmp_path):
    _stage(tmp_path)
    assert CZ.main([str(tmp_path / T)]) == 0


def test_a_copy_that_is_not_its_programs_bytes_fails(tmp_path, capsys):
    _stage(tmp_path)
    # the old one-variant sse2 build under its old name: not the fat program
    (tmp_path / T / "momwire-nec5-razor2p-sse2.exe").write_bytes(b"one-variant sse2")
    assert CZ.main([str(tmp_path / T)]) == 1
    assert "momwire-nec5-razor2p-sse2.exe is not a copy of" in capsys.readouterr().out


def test_the_workflow_gates_the_staged_tree_and_the_zip():
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "windows-nopython"
    ]["steps"]
    runs = "\n".join(s.get("run", "") for s in steps)
    assert "scripts/windows_fat/check_zip.py dist\\momwire-nec5-windows-x64" in runs
    assert 'scripts/windows_fat/check_zip.py "dist\\$base.zip"' in runs


def test_the_workflow_runs_no_corpus_under_sde():
    """The whole-corpus SDE Westmere pass is gone (over 2 h a program; Steve,
    11-22); check_link.py's static instruction scan stands in its place.
    The job's gates run in two jobs of their own (momwire#2331), so all
    three are held."""
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    trio = ("windows-nopython", "windows-nopython-fat", "windows-nopython-launcher")
    steps = [s for j in trio for s in jobs[j]["steps"]]
    assert [s for s in steps if "--sde" in s.get("run", "")]  # the 3-deck pass
    assert not [
        s
        for s in steps
        if "--sde" in s.get("run", "") and "tests/fixtures " in s.get("run", "")
    ]
    (link,) = [
        s
        for s in jobs["windows-nopython"]["steps"]
        if s.get("name", "").startswith("the fat link")
    ]
    assert "scripts/windows_fat/check_link.py" in link["run"]


def test_the_gate_jobs_run_the_staged_tree_for_both_bases():
    """momwire#2331: the corpus gates moved off windows-nopython's runner, one
    runner per basis. Each gate job waits for the build, reads the tree it
    hands over (the signed bytes, not a build of its own), and together the
    matrix still names both bases, avx2 and sse2 inside each step."""
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    (handoff,) = [
        s
        for s in jobs["windows-nopython"]["steps"]
        if s.get("name") == "hand the staged tree to the gate jobs"
    ]
    name = handoff["with"]["name"]
    assert "dist/momwire-nec5-windows-x64" in handoff["with"]["path"]
    assert "dist/one" in handoff["with"]["path"]
    for gate in ("windows-nopython-fat", "windows-nopython-launcher"):
        job = jobs[gate]
        # The launcher job also takes windows-reference's built extensions
        # (momwire#2227: it installs them instead of compiling its own).
        assert job["needs"] == (
            ["windows-nopython", "windows-reference"]
            if gate.endswith("-launcher")
            else "windows-nopython"
        )
        assert job["strategy"]["matrix"]["basis"] == ["razor2p", "bs2"]
        assert job["strategy"]["fail-fast"] is False
        fetched = [
            s
            for s in job["steps"]
            if s.get("uses", "").startswith("actions/download-artifact")
        ]
        reference = [{"name": "windows-reference-ext", "path": "src/momwire"}]
        assert [s["with"] for s in fetched] == [{"name": name, "path": "dist"}] + (
            reference if gate.endswith("-launcher") else []
        )
        assert not [s for s in job["steps"] if "cmake" in s.get("run", "")]
        runs = "\n".join(s.get("run", "") for s in job["steps"])
        assert "foreach ($v in 'avx2', 'sse2')" in runs
    fat = "\n".join(s.get("run", "") for s in jobs["windows-nopython-fat"]["steps"])
    # forced, by name, win7 and SDE
    assert fat.count("scripts/windows_fat/fat_compare.py") == 4
    assert "--by-name" in fat
    assert "venv" not in fat  # no momwire environment on this runner
    assert (
        "tests/fixtures scripts/core_split/nx_decks scripts/core_split/bs2_stream_decks"
        in fat
    )
    launcher = "\n".join(
        s.get("run", "") for s in jobs["windows-nopython-launcher"]["steps"]
    )
    assert "scripts/core_split/exe_compare.py" in launcher
    assert "tests/test_standalone_nopython.py" in launcher
