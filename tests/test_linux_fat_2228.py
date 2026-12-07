"""The fat Linux programs (momwire#2228): the tarball's tree, the ELF
rewrite's namespace rule, the link check's readers, and the workflow's gates.

No executable is built here: each rule is held on synthetic input. The
standalone workflow runs the same scripts on the real build
(build_release_linux.sh runs scripts/linux_fat/check_link.py on every fat
link; `linux-artifact` checks the tarball; `linux-fat` compares each path).
"""

from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "standalone.yml"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


CT = _load("linux_check_tarball", ROOT / "scripts" / "linux_fat" / "check_tarball.py")
CL = _load("linux_check_link", ROOT / "scripts" / "linux_fat" / "check_link.py")
FE = _load("fat_elf_avx2", ROOT / "standalone" / "fat_elf_avx2.py")

T = CT.TOP
GOOD = sorted(set(CT.expected_programs()) | {f"{T}/README.txt"})


# --- the tarball --------------------------------------------------------------


def test_four_fat_programs_and_their_old_names():
    progs = CT.expected_programs()
    assert sorted(p for p in progs if p == progs[p]) == sorted(
        f"{T}/{p}" for p in CT.PROGRAMS
    )
    for p in CT.PROGRAMS:
        for v in ("avx2", "sse2"):
            assert progs[f"{T}/{p}-{v}"] == f"{T}/{p}"
    assert len(progs) == 12


def test_the_expected_tree_passes():
    assert CT.tree_problems(GOOD) == []


@pytest.mark.parametrize(
    "extra",
    [
        f"{T}/momwire-nec5-razor2p-linux-legacy",
        f"{T}/README-linux-aarch64.txt",
        f"{T}/momwire-nec2c-sinusoidal-linux",  # not shipped yet (momwire#2065)
        "stray.txt",
    ],
)
def test_a_stray_file_fails(extra):
    assert CT.tree_problems([*GOOD, extra]) == [f"unexpected {extra}"]


@pytest.mark.parametrize(
    "missing",
    [f"{T}/momwire-nec42-linux", f"{T}/momwire-nec5-bs2-linux-sse2", f"{T}/README.txt"],
)
def test_a_missing_file_fails(missing):
    assert CT.tree_problems([n for n in GOOD if n != missing]) == [f"missing {missing}"]


def _tarball(tmp_path: Path, *, sse2_regular: bool = False) -> Path:
    """A tarball of the expected tree: each program a regular executable file,
    its old names hard links to it (or, `sse2_regular`, razor2p's -sse2 name
    a regular file of its own: a one-variant build left in place)."""
    out = tmp_path / f"{T}.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for name in GOOD:
            fat = CT.expected_programs().get(name)
            info = tarfile.TarInfo(name)
            if (
                fat is not None
                and name != fat
                and not (sse2_regular and name.endswith("razor2p-linux-sse2"))
            ):
                info.type = tarfile.LNKTYPE
                info.linkname = fat
                tar.addfile(info)
                continue
            data = name.encode()
            info.size = len(data)
            info.mode = 0o755 if fat is not None else 0o644
            tar.addfile(info, io.BytesIO(data))
    return out


def test_the_tarball_with_hard_links_passes(tmp_path):
    assert CT.main([str(_tarball(tmp_path))]) == 0


def test_an_old_name_that_is_its_own_file_fails(tmp_path, capsys):
    assert CT.main([str(_tarball(tmp_path, sse2_regular=True))]) == 1
    assert "2 regular files among its names" in capsys.readouterr().out


def test_the_picking_scripts_are_gone():
    for p in CT.PROGRAMS:
        assert not (ROOT / "standalone" / "release" / p).exists(), p


# --- the ELF rewrite's rule ---------------------------------------------------


@pytest.mark.parametrize(
    ("mangled", "own"),
    [
        ("_ZN3mwa3exe6answerERKSs", True),  # mwa::exe::answer
        ("_ZN4mwas3exe6answerERKSs", True),  # the serial copy's
        ("_ZN7mwa_xsf6cyl_k0Ed", True),  # mwa_xsf::cyl_k0
        ("_Z23mwa_razor_cplx_bracketsPKdS0_", True),  # a renamed free function
        ("_ZN2mw3exe6answerERKSs", False),  # the sse2 copy's
        ("_ZN3mws3exe6answerERKSs", False),
        ("_ZNSt6vectorIdSaIdEE17_M_realloc_insertEv", False),  # std::, shared
        ("_ZN8mw_times5stateEv", False),  # a header's own namespace, shared
        ("_ZN4mwaxE", False),  # `mwax`: no avx2 namespace
        ("_ZN9mwa_extra3fooEv", True),
        ("_ZN5mwabc3fooEv", False),  # `mwabc`, not `mwa_...`
    ],
)
def test_the_avx2_namespaces_are_read_length_checked(mangled, own):
    assert FE.in_avx2_namespace(mangled) is own
    assert CL.in_avx2_namespace(mangled) is own


def test_only_init_array_sections_are_read():
    h = (
        "  5 .text         00000010  0000000000000000\n"
        " 12 .init_array   00000008  0000000000000000\n"
        " 13 .init_array.00099 00000008  0000000000000000\n"
        " 14 .fini_array   00000008  0000000000000000\n"
    )
    assert FE.init_sections(h) == {".init_array", ".init_array.00099", ".fini_array"}


# --- the link check's readers -------------------------------------------------

MAP = """\
Discarded input sections

 .text          0x0000000000000000        0x0 CMakeFiles/mw_core.dir/a.cpp.o

Linker script and memory map

.init_array     0x0000000000403000       0x18
 *(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*))
 .init_array    0x0000000000403000        0x8 /usr/lib/crtbegin.o
 .init_array    0x0000000000403008       0x10 CMakeFiles/mw_core.dir/a.cpp.o
                0x0000000000403018                PROVIDE (__init_array_end = .)

mwa_init_array  0x0000000000404000       0x10
 mwa_init_array
                0x0000000000404000       0x10 libmw_avx2_fat.a(mw_avx2.o)
                0x0000000000404000                __start_mwa_init_array

.text           0x0000000000401000      0x300
 *fill*         0x0000000000401000       0x10
 .text._ZN2mw1fEv
                0x0000000000401010      0x100 CMakeFiles/mw_core.dir/a.cpp.o
                0x0000000000401010                mw::f()
 .text          0x0000000000401110      0x1f0 libmw_avx2_fat.a(mw_avx2.o)
"""


def test_the_map_reader_takes_wrapped_and_one_line_input_sections():
    secs = CL.parse_map(MAP)
    assert ("mwa_init_array", "mwa_init_array", 0x404000, 0x10, CL.AVX2_MEMBER) in secs
    assert (
        ".text",
        ".text._ZN2mw1fEv",
        0x401010,
        0x100,
        "CMakeFiles/mw_core.dir/a.cpp.o",
    ) in secs
    assert (
        ".init_array",
        ".init_array",
        0x403008,
        0x10,
        "CMakeFiles/mw_core.dir/a.cpp.o",
    ) in secs
    # the discarded list before the memory map is not a placement
    assert all(s[2] for s in secs)
    assert len(secs) == 5


DISASM = """\
0000000000000000 <_ZN2mw4fillEPd>:
   0:\tmov    %rbx,0x8(%rsp)
   5:\tmovupd (%rcx,%rdx,1),%xmm0
   a:\tmulsd  0x0(%rip),%xmm0
  12:\tcall   17 <_ZN2k14gEv>
  17:\tverr   %ax
  1a:\ttzcnt  %rcx,%rax
"""


def test_the_baseline_has_no_avx_instruction():
    assert CL.avx_instructions(DISASM) == []


@pytest.mark.parametrize(
    "line",
    [
        "  1f:\tvmovupd (%rcx),%ymm0",
        "  1f:\tvzeroupper",
        "  1f:\tvfmadd231sd %xmm2,%xmm1,%xmm0",
        "  1f:\tvaddsd %xmm2,%xmm1,%xmm0",  # VEX on xmm registers: still AVX
        "  1f:\tandn   %rcx,%rax,%rdx",
        "  1f:\tshlx   %rcx,%rax,%rdx",
        "  1f:\tkmovw  %k1,%eax",
    ],
)
def test_an_avx_family_instruction_is_found(line):
    (hit,) = CL.avx_instructions(DISASM + line + "\n")
    assert hit[0] == "_ZN2mw4fillEPd"


# --- the workflow -------------------------------------------------------------


def _jobs():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def test_the_fat_gate_runs_every_engine_against_its_references():
    jobs = _jobs()
    fat = jobs["linux-fat"]
    assert set(fat["needs"]) == {"linux-artifact", "linux-reference"}
    programs = [leg["program"] for leg in fat["strategy"]["matrix"]["include"]]
    assert sorted(programs) == sorted(CT.PROGRAMS)
    runs = "\n".join(s.get("run", "") for s in fat["steps"])
    assert (
        "scripts/windows_fat/fat_compare.py $R/$P $v $REF/$P-$v tests/fixtures" in runs
    )
    assert "--by-name" in runs
    assert "--sde $SDE --cpu $cpu" in runs
    assert "scripts/linux_fat/check_pick.sh" in runs
    assert "linux-fat" in jobs["release-linux"]["needs"]
    ref = "\n".join(s.get("run", "") for s in jobs["linux-reference"]["steps"])
    assert "MW_LINUX_BUILD=reference" in ref


def test_the_artifact_job_checks_the_tarball_and_the_build_checks_the_link():
    runs = "\n".join(s.get("run", "") for s in _jobs()["linux-artifact"]["steps"])
    assert (
        "scripts/linux_fat/check_tarball.py dist/momwire-nec5-linux-x86_64.tar.gz"
        in runs
    )
    script = (ROOT / "standalone" / "build_release_linux.sh").read_text()
    assert "scripts/linux_fat/check_link.py" in script
    assert "build $basis fat" in script


def test_the_one_variant_builds_are_not_shipped():
    """The tarball's -avx2 / -sse2 names are the fat program; no job copies
    a one-variant build into it."""
    script = (ROOT / "standalone" / "build_release_linux.sh").read_text()
    assert 'ln "$STAGE/$cmd" "$STAGE/$cmd-$v"' in script
    for job in ("linux", "linux-nec42", "linux-nec42-bs"):
        runs = "\n".join(s.get("run", "") for s in _jobs()[job]["steps"])
        assert "-linux-$v " not in runs, job
