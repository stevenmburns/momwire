"""The fat MinGW-w64 build's avx2 copies with functions of their own
(MW_EXE_VARIANT=fat under MinGW, CMakeLists.txt; momwire#2277).

    python fat_pe_avx2.py --objcopy OBJCOPY --nm NM --objdump OBJDUMP LIB.a

LIB.a holds `mw_core_mwa`'s and `mw_core_mwas`'s objects, compiled -mavx2
-mfma. What fat_elf_avx2.py says of ELF holds here: a template or inline
function outside the avx2 namespaces has one name in every copy, the link
keeps the first body it meets, and that is the sse2 objects'. Measured on
v0.112.0's two programs, avx2 code called 96 (bs2) and 75 (razor2p) bodies
that exist only in the sse2 build. So every function the archive defines
outside those namespaces is renamed `mwa$<name>`, definition and every
reference, in place. Data symbols keep their names (one value, one
identity), as in the other two fat builds. Names only: no code changes.

What PE needs beyond the symbol rename is the SECTION names. gcc puts each
such function in a COMDAT section named after it, `.text$<name>`, with its
unwind data in `.pdata$<name>` and `.xdata$<name>`, and GNU ld folds the
unwind sections by that name (pe_comdat_prefix.sh met the same rule in
OpenBLAS's archives). With the symbols alone renamed, 246 of razor2p's 247
renamed bodies lost their unwind rows to the sse2 objects', and an exception
could not have passed through them. So each such section becomes
`<base>$mwa$<name>`, its section symbol too. And a `.refptr.<name>` stub, the
pointer gcc reads an external's address through, is a COMDAT of its own:
kept, it would fold into the sse2 objects' stub and hand the avx2 code the
sse2 body's address, so a stub of a renamed function becomes
`.refptr.mwa$<name>`.

The two avx2 copies share one prefix, so their duplicates still fold among
themselves, mwa's first. PE has no section groups, so the one-object step
fat_elf_avx2.py needs (`ld -r`) is not needed. The constructors are
defer_ctors.cmake's, run after this. scripts/windows_static/check_fat_link.py
holds the linked image to the result.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from fat_elf_avx2 import PREFIX, defined_functions, in_avx2_namespace

REFPTR = ".refptr."
# `  12 .text$_ZN3fooEv  00000010  ...` (objdump -h)
_SECTION = re.compile(r"^\s*\d+\s+(\S+\$\S+)\s+[0-9a-f]{8,16}\s", re.M)


def comdat_sections(objdump_h: str) -> set[str]:
    """The `<base>$<suffix>` section names in `objdump -h` text."""
    return set(_SECTION.findall(objdump_h))


def renamed(name: str, functions: set[str]) -> str | None:
    """A symbol's or a section suffix's new name, or None to keep it: a
    renamed function, a `.refptr.` stub of one, or a part gcc split from one
    (`<name>.cold`, `<name>.part.0`)."""
    if name.startswith(REFPTR):
        target = renamed(name[len(REFPTR) :], functions)
        return None if target is None else REFPTR + target
    if name in functions or name.split(".", 1)[0] in functions:
        return PREFIX + name
    return None


def rename_plan(
    functions: set[str], defined: set[str], sections: set[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """(symbols, sections) to rename, old name -> new."""
    syms = {f: PREFIX + f for f in functions}
    for n in defined:
        if new := renamed(n, functions):
            syms[n] = new
    secs = {}
    for s in sections:
        base, suffix = s.split("$", 1)
        if new := renamed(suffix, functions):
            # the section's own symbol carries its name, and ld compares them
            secs[s] = syms[s] = f"{base}${new}"
    return syms, secs


def defined_symbols(nm: str, lib: Path) -> set[str]:
    out = subprocess.run(
        [nm, "--defined-only", str(lib)], capture_output=True, text=True, check=True
    ).stdout
    return {f[2] for f in map(str.split, out.splitlines()) if len(f) == 3}


def own(name: str) -> bool:
    return name.startswith(PREFIX) or in_avx2_namespace(name)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objcopy", required=True)
    ap.add_argument("--nm", required=True)
    ap.add_argument("--objdump", required=True)
    ap.add_argument("lib", type=Path)
    a = ap.parse_args(argv)
    functions = {n for n in defined_functions(a.nm, a.lib) if not own(n)}
    h = subprocess.run(
        [a.objdump, "-h", str(a.lib)], capture_output=True, text=True, check=True
    ).stdout
    syms, secs = rename_plan(
        functions, defined_symbols(a.nm, a.lib), comdat_sections(h)
    )
    if functions:
        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "symbols.txt"
            table.write_text(
                "".join(f"{o} {n}\n" for o, n in sorted(syms.items())), newline="\n"
            )
            args = Path(tmp) / "sections.txt"
            args.write_text(
                "".join(f"--rename-section={o}={n}\n" for o, n in sorted(secs.items())),
                newline="\n",
            )
            subprocess.run(
                [a.objcopy, f"--redefine-syms={table}", f"@{args}", str(a.lib)],
                check=True,
            )
    left = {n for n in defined_functions(a.nm, a.lib) if not own(n)}
    if left:
        raise SystemExit(f"{a.lib}: {len(left)} functions kept a shared name: {left}")
    print(
        f"{a.lib.name}: {len(functions)} functions renamed {PREFIX}<name>,"
        f" {len(secs)} COMDAT sections with them"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
