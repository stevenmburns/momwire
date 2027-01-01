"""The fat MinGW-w64 executable's avx2 path runs avx2 bodies (momwire#2277):
standalone/fat_pe_avx2.py's rewrite, and the link gate that holds it
(scripts/windows_static/check_fat_link.py).

No MinGW compiler is needed: the objects are written here in the shapes gcc
emits (tests/_coff.py), and GNU binutils' PE targets rewrite, link and read
them. The standalone workflow runs the same two scripts on the real build.
"""

from __future__ import annotations

import importlib.util
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from _coff import ADDR32NB, ADDR64, DATA, RDATA, REL32, Section, write_object

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "standalone"))

import fat_pe_avx2 as FP  # noqa: E402 -- standalone/ is no package


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CK = _load(
    "windows_check_fat_link", ROOT / "scripts" / "windows_static" / "check_fat_link.py"
)

SHARED = "_ZNK11mw568_below8SixBelow8lanes_atEv"
STATE = "_ZZN8mw_times5stateEvE1s"  # data: one identity in the image
SSE2_BODY = bytes.fromhex("660f58c1c3")  # addpd %xmm1,%xmm0; ret
AVX2_BODY = bytes.fromhex("c5fd58c1c3")  # vaddpd %ymm1,%ymm0,%ymm0; ret


def _pe_binutils() -> bool:
    if not all(shutil.which(t) for t in ("ld", "ar", "nm", "objcopy", "objdump")):
        return False
    v = subprocess.run(["ld", "-V"], capture_output=True, text=True, check=False)
    return "i386pep" in v.stdout


needs_pe = pytest.mark.skipif(
    not _pe_binutils(), reason="binutils here has no x86-64 PE target"
)


def _copy(ns: str, body: bytes) -> list[Section]:
    """One copy's object: `<ns>::f` calls the shared inline function, reads
    its address through a `.refptr.` stub, and reads the shared static."""
    f = f"_ZN{len(ns)}{ns}1fEv"
    stub = f".refptr.{SHARED}"
    code = (
        bytes.fromhex("e800000000")  # call SHARED
        + bytes.fromhex("488b0500000000")  # mov stub(%rip),%rax
        + bytes.fromhex("488d0500000000")  # lea STATE(%rip),%rax
        + b"\xc3"
    )
    return [
        Section(
            ".text",
            code,
            symbols=[(f, 0, True)],
            relocs=[(1, SHARED, REL32), (8, stub, REL32), (15, STATE, REL32)],
        ),
        Section(f".text${SHARED}", body, comdat=True, symbols=[(SHARED, 0, True)]),
        Section(
            f".xdata${SHARED}",
            b"\1\0\0\0",
            RDATA,
            comdat=True,
            align=4,
            symbols=[(".Lx", 0, False)],
        ),
        Section(
            f".pdata${SHARED}",
            struct.pack("<III", 0, len(body), 0),
            RDATA,
            comdat=True,
            align=4,
            relocs=[(0, SHARED, ADDR32NB), (4, SHARED, ADDR32NB), (8, ".Lx", ADDR32NB)],
        ),
        Section(
            f".rdata${stub}",
            bytes(8),
            RDATA,
            comdat=True,
            align=8,
            symbols=[(stub, 0, True)],
            relocs=[(0, SHARED, ADDR64)],
        ),
        Section(
            f".data${STATE}", bytes(8), DATA, comdat=True, symbols=[(STATE, 0, True)]
        ),
    ]


def _link(tmp: Path, *, rewrite: bool) -> tuple[Path, Path, Path]:
    """The fat link in small: sse2 objects first, the avx2 archive whole."""
    sse2 = tmp / "mw_core.dir"
    sse2.mkdir()
    write_object(sse2 / "a.cpp.obj", _copy("mw", SSE2_BODY))
    members = []
    for ns in ("mwa", "mwas"):
        members.append(tmp / f"{ns}.obj")
        write_object(members[-1], _copy(ns, AVX2_BODY))
    lib = tmp / "libmw_avx2_deferred.a"
    subprocess.run(["ar", "qc", str(lib), *map(str, members)], check=True)
    if rewrite:
        tools = ["--objcopy", "objcopy", "--nm", "nm", "--objdump", "objdump"]
        assert FP.main([*tools, str(lib)]) == 0
    subprocess.run(["ranlib", str(lib)], check=True)
    exe = tmp / "fat.exe"
    cmd = ["ld", "-m", "i386pep", "-e", "_ZN2mw1fEv", "-o", str(exe)]
    cmd += [str(sse2 / "a.cpp.obj"), "--whole-archive", str(lib)]
    subprocess.run(cmd, check=True)
    return exe, lib, sse2


def _symbols(exe: Path) -> dict[str, int]:
    out = subprocess.run(
        ["nm", str(exe)], capture_output=True, text=True, check=True
    ).stdout
    return {
        f[2]: int(f[0], 16) for f in map(str.split, out.splitlines()) if len(f) == 3
    }


def _section(exe: Path, name: str) -> tuple[int, bytes]:
    """(address, contents) of an image section."""
    b = exe.read_bytes()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    n, optional = (struct.unpack_from("<H", b, pe + o)[0] for o in (6, 20))
    base = struct.unpack_from("<Q", b, pe + 24 + 24)[0]
    for i in range(n):
        h = pe + 24 + optional + 40 * i
        size, rva, _, at = struct.unpack_from("<IIII", b, h + 8)
        if b[h : h + 8].rstrip(b"\0") == name.encode():
            return base + rva, b[at : at + size]
    raise AssertionError(f"no {name}")


@needs_pe
def test_the_gate_fails_on_the_shared_body(tmp_path, capsys):
    exe, lib, sse2 = _link(tmp_path, rewrite=False)
    assert CK.main([str(exe), str(lib), str(sse2)]) == 1
    out = capsys.readouterr().out
    assert f"SHARED defined {SHARED}" in out
    assert f"SHARED stub .refptr.{SHARED}" in out
    assert f"SSE2 BODY {SHARED}: 2 references" in out
    assert AVX2_BODY not in _section(exe, ".text")[1]


@needs_pe
def test_the_rewrite_gives_the_avx2_path_its_own_body(tmp_path, capsys):
    exe, lib, sse2 = _link(tmp_path, rewrite=True)
    assert CK.main([str(exe), str(lib), str(sse2)]) == 0, capsys.readouterr().out
    syms = _symbols(exe)
    mine = syms[f"mwa${SHARED}"]
    base, text = _section(exe, ".text")
    assert text[mine - base :].startswith(AVX2_BODY)
    assert text[syms[SHARED] - base :].startswith(SSE2_BODY)
    # the two avx2 copies share the one renamed body
    assert text.count(AVX2_BODY) == 1
    # the address taken through the stub is the avx2 body's
    at, rdata = _section(exe, ".rdata")
    stub = syms[f".refptr.mwa${SHARED}"] - at
    assert struct.unpack_from("<Q", rdata, stub)[0] == mine
    # it kept its unwind row (folded with the sse2 one's when only symbols move)
    image_base = base - 0x1000
    _, pdata = _section(exe, ".pdata")
    rows = {struct.unpack_from("<I", pdata, i)[0] for i in range(0, len(pdata), 12)}
    assert {mine - image_base, syms[SHARED] - image_base} <= rows
    # data keep one identity
    assert f"mwa${STATE}" not in syms


def test_the_plan_moves_functions_and_their_sections_only():
    syms, secs = FP.rename_plan(
        {"_Zf"},
        {"_Zf", "_Zf.cold", ".refptr._Zf", ".refptr._Zd", "_Zd", "_Zf2"},
        {".text$_Zf", ".xdata$_Zf", ".rdata$.refptr._Zf", ".data$_Zd", ".text$_Zf2"},
    )
    assert secs == {
        ".text$_Zf": ".text$mwa$_Zf",
        ".xdata$_Zf": ".xdata$mwa$_Zf",
        ".rdata$.refptr._Zf": ".rdata$.refptr.mwa$_Zf",
    }
    assert syms == secs | {
        "_Zf": "mwa$_Zf",
        "_Zf.cold": "mwa$_Zf.cold",
        ".refptr._Zf": ".refptr.mwa$_Zf",
    }


def test_the_gate_reads_a_reference_without_a_definition():
    rows = CK.nm_rows("a.obj:\n                 U _Zf\n0000 T _ZN3mwa1gEv\n")
    assert CK.input_violations(rows, {"_Zf"}) == {"_Zf": "referenced"}


def test_every_fat_mingw_build_is_gated():
    for name, job, n in (
        ("standalone.yml", "windows-single", 1),
        ("windows-static.yml", "build", 1),
        ("windows-static.yml", "ucrt64", 2),
    ):
        wf = yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())
        steps = wf["jobs"][job]["steps"]
        runs = "\n".join(s.get("run", "") for s in steps)
        assert runs.count("check_fat_link.py") == n, (name, job)
        # the gate needs the image's symbols
        if "strip single-fat" in runs:
            assert runs.index("check_fat_link.py") < runs.index("strip single-fat")
        install = " ".join(str(s.get("with", {}).get("install", "")) for s in steps)
        assert "x86_64-python" in install, (name, job)
