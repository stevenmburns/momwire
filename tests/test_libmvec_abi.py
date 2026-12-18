"""Every compiled accelerator calls only vector-math routines glibc has
(momwire#2303).

The libmvec blocks in the C++ (`_mw_core.h` and five more files, one shared
condition) declare `cos`, `sin` and `exp` with `declare simd simdlen(4)`.
For a double that names AVX2's four-wide ABI, `_ZGVdN4v_*`, which glibc's
libmvec provides. In an SSE2 compile, GCC 11 reads the same declaration as a
four-wide SSE2 routine, `_ZGVbN4v_cos`, and glibc has no such symbol: its
SSE2 double routines are two-wide (`_ZGVbN2v_*`). The library then fails to
load with "undefined symbol: _ZGVbN4v_cos", and the variant is lost. Newer
GCCs (our wheels' toolchain, and ubuntu-24.04's GCC 13) never emit that call,
which is why only a GCC 11 build shows the bug: CI's `linux-gcc11` job runs
this module on ubuntu-22.04 for exactly that reason.

The check reads the undefined dynamic symbols of each built library rather
than importing it, so it names the offending routine. glibc's x86_64 libmvec
exports, by ISA letter: double b2 c4 d4 e8, float (name ending in f) b4 c8
d8 e16.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import momwire

pytestmark = pytest.mark.skipif(
    not (sys.platform.startswith("linux") and platform.machine() == "x86_64"),
    reason="libmvec's vector ABI is a Linux x86_64 question",
)

# glibc libmvec, x86_64: the lane count it exports per ISA letter.
_DOUBLE_LANES = {"b": 2, "c": 4, "d": 4, "e": 8}
_FLOAT_LANES = {"b": 4, "c": 8, "d": 8, "e": 16}
_VECTOR_SYMBOL = re.compile(r"_ZGV([bcde])N(\d+)v+_(\w+)")


def _libraries():
    pkg = Path(momwire.__file__).parent
    return sorted(pkg.glob("_*.so"))


def _undefined(lib):
    out = subprocess.run(
        ["nm", "-D", "--undefined-only", str(lib)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {m.group(0) for m in _VECTOR_SYMBOL.finditer(out)}


def _glibc_has(symbol):
    isa, lanes, name = _VECTOR_SYMBOL.fullmatch(symbol).groups()
    table = _FLOAT_LANES if name.endswith("f") else _DOUBLE_LANES
    return table[isa] == int(lanes)


@pytest.mark.skipif(shutil.which("nm") is None, reason="needs binutils' nm")
def test_every_vector_math_call_is_one_glibc_exports():
    libs = _libraries()
    if not libs:
        pytest.skip("no compiled accelerators in this install")
    missing = {
        lib.name: sorted(s for s in _undefined(lib) if not _glibc_has(s))
        for lib in libs
    }
    missing = {k: v for k, v in missing.items() if v}
    assert not missing, (
        "libraries call vector-math routines glibc's libmvec does not export "
        f"(momwire#2303): {missing}"
    )


def test_the_check_tells_the_bad_spelling_from_the_good():
    # The routine GCC 11 emitted in the SSE2 build, and its neighbours.
    assert not _glibc_has("_ZGVbN4v_cos")
    assert _glibc_has("_ZGVbN2v_cos")
    assert _glibc_has("_ZGVdN4v_cos")
    assert _glibc_has("_ZGVbN4v_cosf")
    assert not _glibc_has("_ZGVdN8v_exp")


@pytest.mark.parametrize("variant", ["_sse2", "_avx2"])
def test_both_variants_of_each_accelerator_load(variant):
    if variant == "_avx2":
        flags = (
            Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
        )
        if " avx2" not in flags:
            pytest.skip("this CPU has no AVX2")
    libs = [p for p in _libraries() if p.name.split(".")[0].endswith(variant)]
    if not libs:
        pytest.skip(f"no {variant} libraries built")
    # One fresh interpreter per library, loading the file itself: the two
    # variants of one accelerator register the same pybind11 types, so they
    # cannot share a process, and importing `momwire` would load one first.
    loader = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location(sys.argv[1], sys.argv[2]); "
        "spec.loader.exec_module(importlib.util.module_from_spec(spec))"
    )
    failed = {}
    for lib in libs:
        name = "momwire." + lib.name.split(".")[0]
        r = subprocess.run(
            [sys.executable, "-c", loader, name, str(lib)],
            capture_output=True,
            text=True,
        )
        if r.returncode:
            failed[lib.name] = r.stderr.strip().splitlines()[-1:]
    assert not failed, f"accelerators that do not load (momwire#2303): {failed}"
