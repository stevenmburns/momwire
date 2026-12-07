"""The fat Linux build's avx2 copies as one relocatable object whose
functions are their own and whose initializers never run at start-up
(MW_EXE_VARIANT=fat on Linux, CMakeLists.txt; momwire#2228).

    python fat_elf_avx2.py --ld LD --objcopy OBJCOPY --nm NM --ar AR
        --objdump OBJDUMP --out LIB.a OBJ [OBJ ...]

The objects are `mw_core_mwa`'s and `mw_core_mwas`'s, compiled -mavx2 -mfma
with every namespace the serial copy renames renamed again (`mwa`,
`mwas_xsf`, ...). They become ONE object, `mw_avx2.o` (`ld -r`: the two
copies' duplicate COMDATs folded among themselves, mwa's first, as a
one-variant link keeps `mw`'s before `mws`'s), then two rewrites, names and
section names only, no code:

1. FUNCTIONS. A template or inline function outside those namespaces has one
   name in every copy -- `std::`, and momwire's own headers' namespaces
   (`mw_times`, `mw568_below`, ...) -- and an ELF link keeps ONE body per
   name: the first it meets, the sse2 objects' (linked before this object).
   The avx2 path would call sse2-compiled bodies: correct, but not the
   one-variant avx2 executable's bits, nor its speed (razor2p: 278 such
   functions, `mw568_below::SixBelow::lanes_at` among them, the Sommerfeld
   lanes that are __m256d under avx2 and two __m128d under sse2). The MSVC
   build renames them for the same reason (fat_private_comdats.py, run
   44003593261), and so does this: every function the object defines
   outside the avx2 namespaces (`nm` T, and every W, the form a COMDAT
   function takes on ELF) is renamed `mwa$<name>`, definition and every
   reference. Data symbols keep their names: one value, one identity (the
   timings main() reads, an exception's typeinfo).
   Why names and not visibility (`objcopy --localize-hidden`): libstdc++
   declares `std::` default-visibility, so 274 of razor2p's 1115 such
   functions would keep global names. Why one object first: an ELF COMDAT
   group is folded by its signature, which is not always a renamed symbol
   (a destructor's D1/D2 aliases sit in a D5 group), so the group of a
   renamed body folds into the sse2 group of the same signature and the
   body goes with it (renamed per object, razor2p's link failed on exactly
   that: `mwa$_ZN12AbortedErrorD1Ev` undefined); `--force-group-allocation` dissolves
   every group once the copies' own duplicates are folded, and a GNU_UNIQUE
   object (`nm` u, a static local of an inline function) is then made weak,
   so it folds into the sse2 objects' definition, as it would have in its
   group.

2. INITIALIZERS. A dynamic initializer in an avx2 TU is compiled -mavx2 like
   the rest of it, and glibc runs every `.init_array` entry before main(): on
   a CPU without AVX the executable would fault before it could ask the CPU
   anything (the MinGW build did exactly that under Intel SDE as Westmere).
   The object's `.init_array` becomes `mwa_init_array`, a name the default
   linker script does not place in `.init_array`; being a C identifier, it
   gets the linker's `__start_mwa_init_array` / `__stop_mwa_init_array`, and
   momwire_razor2p.cpp's `run_avx2_initializers` runs the entries, in link
   order as glibc runs its own, only once main() has picked avx2. A
   prioritised `.init_array.N`, a `.ctors`, `.preinit_array` or
   `.fini_array` section has no deferred twin, and fails the build.

The object is archived alone as LIB.a, which CMakeLists.txt links
--whole-archive after the sse2 objects; it stays beside it as mw_avx2.o, with
the rename table, for scripts/linux_fat/check_link.py, which holds the
linked image to both rewrites.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PREFIX = "mwa$"
DEFERRED = "mwa_init_array"
# an avx2 copy's own namespace as the Itanium ABI mangles it: a <source-name>
# (length, identifier) naming `mwa`, `mwas` or `mwa_<x>` / `mwas_<x>`
_SOURCE_NAME = re.compile(r"(\d+)(mwas?(?:_[A-Za-z0-9_]*)?)")


def in_avx2_namespace(mangled: str) -> bool:
    """Whether a mangled name is an avx2 copy's own: a source name in it,
    length-checked, is `mwa`, `mwas`, or one of their `_x` namespaces or
    renamed free functions (`mwa_razor_cplx_brackets`)."""
    for m in _SOURCE_NAME.finditer(mangled):
        n = int(m.group(1))
        name = m.group(2)
        # the length counts the identifier the digits introduce; the regex
        # may have run past it
        if len(name) >= n:
            ident = name[:n]
            if ident in ("mwa", "mwas") or ident.startswith(("mwa_", "mwas_")):
                return True
    return False


def defined_functions(nm: str, obj: Path) -> set[str]:
    out = subprocess.run(
        [nm, "--defined-only", "--extern-only", str(obj)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    names = set()
    for line in out.splitlines():
        f = line.split()
        if len(f) < 3:
            continue
        kind, name = f[1], f[2]
        if kind == "W" or (kind == "T" and not in_avx2_namespace(name)):
            names.add(name)
    return names


def unique_symbols(nm: str, obj: Path) -> set[str]:
    out = subprocess.run(
        [nm, "--defined-only", "--extern-only", str(obj)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return {
        f[2]
        for f in (line.split() for line in out.splitlines())
        if len(f) >= 3 and f[1] == "u"
    }


def init_sections(objdump_h: str) -> set[str]:
    return set(
        re.findall(
            r"^\s*\d+\s+(\.init_array\S*|\.ctors\S*|\.dtors\S*|\.preinit_array\S*|\.fini_array\S*)\s",
            objdump_h,
            re.M,
        )
    )


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ld", required=True)
    ap.add_argument("--objcopy", required=True)
    ap.add_argument("--nm", required=True)
    ap.add_argument("--ar", required=True)
    ap.add_argument("--objdump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("objects", nargs="+")
    a = ap.parse_args(argv)
    out = Path(a.out)
    combined = out.with_name("mw_avx2_combined.o")
    final = out.with_name("mw_avx2.o")
    # one relocatable object: the copies' COMDAT duplicates folded among
    # themselves, then every group dissolved (--force-group-allocation), so
    # a group's other members (a constructor's C1/C2 aliases under its C5
    # signature) go wherever its renamed functions go
    subprocess.run(
        [a.ld, "-r", "--force-group-allocation", "-o", str(combined), *a.objects],
        check=True,
    )
    rename = {n for n in defined_functions(a.nm, combined) if not n.startswith(PREFIX)}
    unique = unique_symbols(a.nm, combined)
    table = out.with_name("mw_avx2_renames.txt")
    table.write_text("".join(f"{n} {PREFIX}{n}\n" for n in sorted(rename)))
    h = subprocess.run(
        [a.objdump, "-h", str(combined)], capture_output=True, text=True, check=True
    ).stdout
    if "GROUP" in h:
        raise SystemExit(
            f"{combined}: a section group survived ld -r --force-group-allocation"
        )
    args = [a.objcopy, f"--redefine-syms={table}"]
    # A GNU_UNIQUE object (`nm` u: a static local of an inline function, its
    # guard) is out of its group now, where a second definition is a
    # multiple-definition error; weak, it folds into the sse2 objects'
    # definition, the one identity those data keep (mw_times::state()::s,
    # the timings main() reads).
    weak = out.with_name("mw_avx2_weaken.txt")
    weak.write_text("".join(f"{n}\n" for n in sorted(unique)))
    args.append(f"--weaken-symbols={weak}")
    sections = init_sections(h)
    for sec in sorted(sections):
        if sec != ".init_array":
            raise SystemExit(
                f"{combined}: {sec} has no deferred twin (fat_elf_avx2.py)"
            )
        args += ["--rename-section", f"{sec}={DEFERRED}"]
    subprocess.run([*args, str(combined), str(final)], check=True)
    combined.unlink()
    out.unlink(missing_ok=True)
    subprocess.run([a.ar, "qcs", str(out), str(final)], check=True)
    print(
        f"{out.name}: {len(a.objects)} avx2 objects as one, {len(rename)} functions renamed"
        f" {PREFIX}<name>, {len(unique)} unique objects weakened, .init_array {'deferred to ' + DEFERRED if sections else 'absent'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
