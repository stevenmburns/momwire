"""The single-file Windows preview's release plumbing (standalone.yml's
`windows-single`, standalone/WINDOWS-SINGLE-FILE.md).

No executable is built here: the zip gate's rules are held on synthetic member
lists, and the workflow, the zip's README and its notices on their text.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import zipfile
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "standalone.yml"
RELEASE = ROOT / "standalone" / "release"
ASSET = "momwire-nec5-windows-x64-single.zip"

_spec = importlib.util.spec_from_file_location(
    "check_single_zip", ROOT / "scripts" / "windows_static" / "check_single_zip.py"
)
CZ = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("check_single_zip", CZ)
_spec.loader.exec_module(CZ)

GOOD = [f"{CZ.TOP}/{n}" for n in sorted(CZ.EXPECTED)]


def _jobs():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def test_the_expected_tree_passes():
    assert CZ.tree_problems(GOOD) == []


@pytest.mark.parametrize(
    "extra",
    [
        f"{CZ.TOP}/libopenblas.dll",
        f"{CZ.TOP}/win7/momwire-nec5-razor2p.exe",
        "stray.txt",
    ],
)
def test_a_stray_file_fails(extra):
    assert CZ.tree_problems([*GOOD, extra]) == [f"unexpected {extra}"]


@pytest.mark.parametrize("missing", sorted(CZ.EXPECTED))
def test_a_missing_file_fails(missing):
    names = [n for n in GOOD if not n.endswith(f"/{missing}")]
    assert CZ.tree_problems(names) == [f"missing {CZ.TOP}/{missing}"]


def test_backslash_members_and_folders_are_read_as_files(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{CZ.TOP}/", "")
        z.writestr(f"{CZ.TOP}\\README.txt", "x")
    with zipfile.ZipFile(path) as z:
        assert CZ.zip_names(z) == [f"{CZ.TOP}/README.txt"]


def test_only_system_dlls_and_the_ucrt_are_allowed():
    ok = ["kernel32.dll", "api-ms-win-crt-math-l1-1-0.dll", "ntdll.dll"]
    assert CZ.disallowed(ok) == []
    for dll in (
        "libgomp-1.dll",
        "libwinpthread-1.dll",
        "libstdc++-6.dll",
        "libopenblas.dll",
        "vcruntime140.dll",
        "msvcrt.dll",  # a UCRT64 build must not mix in the other C runtime
    ):
        assert CZ.disallowed([*ok, dll]) == [dll]


def test_reading_the_imports_releases_the_file(monkeypatch, tmp_path):
    # pefile maps the file, and Windows refuses to delete a mapped file: the
    # zip gate's temporary folder could not be removed (run 44365997347).
    closed = []

    class FakePE:
        DIRECTORY_ENTRY_IMPORT = [type("E", (), {"dll": b"KERNEL32.dll"})]

        def __init__(self, path, fast_load):
            pass

        def parse_data_directories(self, directories):
            pass

        def close(self):
            closed.append(True)

    fake = types.SimpleNamespace(PE=FakePE, DIRECTORY_ENTRY=defaultdict(int))
    monkeypatch.setitem(sys.modules, "pefile", fake)
    assert CZ.imported_dlls(tmp_path / "a.exe") == ["kernel32.dll"]
    assert closed == [True]


def test_the_job_never_runs_on_a_pull_request():
    job = _jobs()["windows-single"]
    # and a dispatch asking for the Linux aarch64 executables alone skips it
    assert job["if"] == (
        "${{ github.event_name != 'pull_request' && inputs.linux_arm64 != 'only' }}"
    )


def test_the_shim_is_one_switch():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert _jobs()["windows-single"]["env"]["MW_EXE_VMATH_SHIM"] in ("ON", "OFF")
    assert text.count('MW_EXE_VMATH_SHIM: "') == 1
    # every build that can take the shim reads the switch, not a literal
    steps = _jobs()["windows-single"]["steps"]
    build = next(s for s in steps if s.get("name", "").startswith("configure + build"))
    assert build["run"].count("-DMW_EXE_VMATH_SHIM=ON") == 1
    assert 'cfg "build-$b-sse2" $basis sse2\n' in build["run"]


SINGLE_JOBS = ["windows-single", "windows-single-launcher", "windows-single-fat"]


def test_the_gate_passes_are_sharded_not_dropped():
    # momwire#2227: the build job hands its staged tree to two gate jobs, one
    # runner per basis. Every pass the one job ran must still run: both bases,
    # and in each, the contract tests, the launcher comparison (avx2, sse2),
    # the SDE gate and fat == one-variant.
    jobs = _jobs()
    for name in SINGLE_JOBS[1:]:
        job = jobs[name]
        # The launcher job also takes windows-reference's built extensions
        # (momwire#2227: it installs them instead of compiling its own).
        assert job["needs"] == (
            ["windows-single", "windows-reference"]
            if name.endswith("-launcher")
            else "windows-single"
        )
        assert job["if"] == jobs["windows-single"]["if"]
        assert job["strategy"]["matrix"]["basis"] == ["razor2p", "bs2"]
        assert job["strategy"]["fail-fast"] is False
        names = [
            s["with"]["name"]
            for s in job["steps"]
            if s.get("uses", "").startswith("actions/download-artifact")
        ]
        assert names == ["windows-single-dist"] + (
            ["windows-reference-ext"] if name.endswith("-launcher") else []
        )
    build = jobs["windows-single"]["steps"]
    hand = [s for s in build if s.get("with", {}).get("name") == "windows-single-dist"]
    assert len(hand) == 1
    assert "single-one" in hand[0]["with"]["path"]
    text = "\n".join(
        s.get("run", "") for n in SINGLE_JOBS[1:] for s in jobs[n]["steps"]
    )
    for needle in (
        "test_standalone_nopython.py",
        "exe_compare.py",
        "'avx2', 'sse2'",
        "'wsm', 'snb', 'hsw'",
        "fat_compare.py",
    ):
        assert needle in text, needle
    # nothing a gate needs is left behind in the build job
    left = "\n".join(s.get("run", "") for s in build)
    for gone in ("pytest", "exe_compare.py", "fat_compare.py", "sde.exe"):
        assert gone not in left, gone


def test_the_release_attach_is_tag_only_and_gated():
    job = _jobs()["release-windows-single"]
    # the build and its two gate jobs (momwire#2227), never the build alone
    assert job["needs"] == SINGLE_JOBS
    assert job["if"] == _jobs()["release-windows"]["if"]
    attach = job["steps"][-1]
    assert attach["with"]["files"] == ASSET


def test_the_msvc_zip_does_not_wait_for_the_preview():
    # the MSVC build and its two gate jobs (momwire#2331), never the preview
    assert _jobs()["release-windows"]["needs"] == [
        "windows-nopython",
        "windows-nopython-fat",
        "windows-nopython-launcher",
    ]


def test_the_readme_states_the_requirement_and_that_it_is_a_preview():
    text = (RELEASE / "README-windows-single.txt").read_text(encoding="utf-8")
    assert "PREVIEW" in text
    assert "momwire-nec5-windows-x64.zip" in text  # the default, named
    assert "Universal C Runtime" in text
    assert "KB2999226" in text
    assert "Visual C++ 2015" in text
    for program in CZ.PROGRAMS:
        assert program in text


def _squash(text):
    return " ".join(text.split())


@pytest.mark.parametrize(
    "needle",
    [
        "The OpenBLAS Project",
        "The University of Tennessee",
        "mingw-w64 project",
        "Lockless Inc.",
        "MinGW-w64 runtime licensing",
        "GCC Runtime Library Exception",
    ],
)
def test_the_notices_carry_each_linked_runtime(needle):
    text = (RELEASE / "THIRD-PARTY-NOTICES-windows-single.txt").read_text(
        encoding="utf-8"
    )
    assert needle in text


@pytest.mark.parametrize(
    "source", ["LICENSE", "extern/xsf/LICENSE", "extern/xsf/LICENSES_bundled.txt"]
)
def test_the_notices_carry_the_in_tree_licences_whole(source):
    # momwire's own and the vendored xsf's, compiled into both programs
    text = (RELEASE / "THIRD-PARTY-NOTICES-windows-single.txt").read_text(
        encoding="utf-8"
    )
    assert _squash((ROOT / source).read_text(encoding="utf-8")) in _squash(text)
