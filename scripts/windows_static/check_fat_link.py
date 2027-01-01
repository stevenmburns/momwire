"""Gate: the avx2 path of the fat MinGW-w64 executable calls no sse2 body.

    python scripts/windows_static/check_fat_link.py EXE AVX2_LIB SSE2_OBJECTS [SSE2_OBJECTS ...]

EXE is the fat executable before `strip`, AVX2_LIB the archive it was linked
from (`libmw_avx2_deferred.a`), SSE2_OBJECTS the directories of the sse2
copies' objects (`CMakeFiles/mw_core.dir`, `CMakeFiles/mw_core_serial.dir`).

The link keeps one body per function name, and the sse2 objects come first.
So an avx2 object that defines or references a function by a name an sse2
object also defines runs the sse2-compiled body (momwire#2277: 96 such bodies
in v0.112.0's bs2, 75 in its razor2p). The printouts do not show it -- they
were the one-variant avx2 program's bytes on every fixture deck -- so this
gate reads the link itself. standalone/fat_pe_avx2.py is what makes each
count zero:

1. INPUTS. No function the sse2 objects define is defined or referenced by
   the archive under the same name, or has its `.refptr.` stub there.
2. IMAGE. No direct call, jump or `lea` in a function of the avx2 copies
   (in one of their namespaces, or renamed `mwa$`) reaches a function the
   sse2 objects define. Read with `objdump -d`, by the image's own symbols.
   Every renamed function of the archive is in the image.

Exits 1 on any violation, and when there was nothing to check.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "standalone"))

from fat_elf_avx2 import PREFIX, in_avx2_namespace

REFPTR = ".refptr."
_LABEL = re.compile(r"^[0-9a-f]+ <(.+)>:$")
# `call 1400 <f>`, `jmp`/`jne`, `lea 0x10(%rip),%rcx  # 1400 <f>`; a target
# inside a function (`<f+0x10>`) is a jump within it, or data
_TARGET = re.compile(r"\t(?:[a-z0-9]+ )*(?:call|j[a-z]+|lea)q?\s.*<([^<>+]+)>$")


def own(name: str) -> bool:
    return name.startswith(PREFIX) or in_avx2_namespace(name)


def nm_rows(text: str) -> list[tuple[str, str]]:
    """(kind, name) of every symbol line of `nm` output, archive or object."""
    rows = []
    for line in text.splitlines():
        f = line.split()
        if len(f) in (2, 3) and len(f[-2]) == 1:
            rows.append((f[-2], f[-1]))
    return rows


def functions(rows: Iterable[tuple[str, str]]) -> set[str]:
    return {n for k, n in rows if k in "TW"}


def input_violations(
    avx2: Iterable[tuple[str, str]], sse2_functions: set[str]
) -> dict[str, str]:
    """Each name by which the avx2 archive would reach an sse2 body -> how."""
    bad = {}
    for kind, name in avx2:
        if name in sse2_functions:
            bad[name] = "referenced" if kind in "Uw" else "defined"
        elif name.startswith(REFPTR) and name[len(REFPTR) :] in sse2_functions:
            bad[name] = "stub"
    return bad


def image_edges(
    disasm: Iterable[str], sse2_functions: set[str]
) -> tuple[Counter[str], set[str], int]:
    """(sse2 body -> references from avx2 functions, those callers, avx2
    functions read) in `objdump -d --no-show-raw-insn` lines."""
    bodies: Counter[str] = Counter()
    callers: set[str] = set()
    n = 0
    fn, mine = "", False
    for raw in disasm:
        line = raw.rstrip()
        if not line.endswith((">:", ">")):
            continue
        if m := _LABEL.match(line):
            fn = m.group(1)
            mine = own(fn)
            n += mine
        elif mine and (m := _TARGET.search(line)) and m.group(1) in sse2_functions:
            bodies[m.group(1)] += 1
            callers.add(fn)
    return bodies, callers, n


def nm(path: Path, *flags: str) -> list[tuple[str, str]]:
    return nm_rows(
        subprocess.run(
            ["nm", *flags, str(path)], capture_output=True, text=True, check=True
        ).stdout
    )


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    exe, lib, *dirs = (Path(a) for a in argv)
    objs = [p for d in dirs for p in sorted(d.rglob("*")) if p.suffix in (".obj", ".o")]
    sse2 = set().union(*(functions(nm(p, "-g", "--defined-only")) for p in objs))
    avx2 = nm(lib, "-g")
    renamed = {n for n in functions(avx2) if n.startswith(PREFIX)}
    print(
        f"{exe.name}: {len(objs)} sse2 objects define {len(sse2)} functions;"
        f" {lib.name} defines {len(functions(avx2))}, {len(renamed)} renamed {PREFIX}<name>"
    )
    fail = 0
    if not sse2 or not functions(avx2):
        print("FAIL: nothing to check")
        return 1

    bad = input_violations(avx2, sse2)
    print(f"inputs: {len(bad)} names the avx2 archive shares with an sse2 function")
    for name, how in sorted(bad.items())[:20]:
        print(f"  SHARED {how} {name}")
    fail |= bool(bad)

    missing = renamed - {n for _, n in nm(exe, "--defined-only")}
    with subprocess.Popen(
        ["objdump", "-d", "--no-show-raw-insn", str(exe)],
        stdout=subprocess.PIPE,
        text=True,
    ) as p:
        bodies, callers, n = image_edges(p.stdout, sse2)
    print(
        f"image: {n} avx2 functions read, {len(callers)} of them reach"
        f" {len(bodies)} sse2 bodies ({sum(bodies.values())} references);"
        f" {len(missing)} renamed functions missing"
    )
    for name, k in bodies.most_common(20):
        print(f"  SSE2 BODY {name}: {k} references")
    for name in sorted(missing)[:20]:
        print(f"  MISSING {name}")
    if bodies or missing or p.returncode or not n:
        fail = 1
    print("FAIL" if fail else "OK")
    return int(fail)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
