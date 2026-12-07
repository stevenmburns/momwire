"""The fat Linux executable's link, read back from its image and map file.

    python scripts/linux_fat/check_link.py EXE MAP BUILD_DIR

The fat build (standalone/CMakeLists.txt, MW_EXE_VARIANT=fat on Linux,
momwire#2228) carries the cores twice: sse2 as objects, avx2 as ONE
relocatable object (`libmw_avx2_fat.a(mw_avx2.o)`, standalone/
fat_elf_avx2.py) compiled -mavx2 -mfma. On a CPU without AVX2 no
instruction of the avx2 copy may run, before main() included. The ELF twin
of scripts/windows_fat/check_link.py; four checks, against the linked bytes:

1. START-UP. Every table glibc runs on its own (`.preinit_array`,
   `.init_array`, `.fini_array`, and the legacy `.ctors` / `.dtors`) is made
   of no input section from the avx2 object, per the map file. Every entry
   of `mwa_init_array` (the avx2 copy's initializers, deferred) is, and
   `MW_EXE_TIMES=1` reports that many run when this runner's avx2 is picked
   and none when sse2 is forced.

2. SHARED NAMES. A global symbol the avx2 object defines whose name is not
   the avx2 copy's own -- in none of its namespaces (`mwa`, `mwas`,
   `mwa_xsf`, ...) and not renamed `mwa$` by fat_elf_avx2.py -- must be
   data (every function was renamed), and the image must hold the sse2
   objects' definition of it, never the avx2 object's: the sse2 path reads
   it too.

3. INSTRUCTIONS. No sse2 or main object holds an AVX-family instruction (a
   VEX mnemonic, a ymm/zmm/k register, BMI1/BMI2), read with `objdump -d`,
   every instruction whatever path reaches it -- the static form of a
   whole-corpus SDE Westmere pass. gcc never emits one without -mavx2 (no
   ISA dispatch of its own), so none is allowed.

4. The counts: how much of `.text` each copy supplies.

Exits 1 on any violation.
"""

from __future__ import annotations

import bisect
import os
import re
import subprocess
import sys
from pathlib import Path

AVX2_MEMBER = "libmw_avx2_fat.a(mw_avx2.o)"
STARTUP = (".preinit_array", ".init_array", ".fini_array", ".ctors", ".dtors")
DEFERRED = "mwa_init_array"
NOT_VEX = {"verr", "verw"}
# VEX-encoded general-purpose instructions (BMI1, BMI2)
NON_V_AVX = {
    "andn",
    "bextr",
    "blsi",
    "blsmsk",
    "blsr",
    "bzhi",
    "mulx",
    "pdep",
    "pext",
    "rorx",
    "sarx",
    "shlx",
    "shrx",
}
# an AT&T register operand: %ymm3, %zmm0, %k1
AVX_REG = re.compile(r"%(?:[yz]mm\d+|k[0-7])\b")
# `  1a:\tvmovupd (%rcx),%ymm0` (objdump -d --no-show-raw-insn)
DISASM_LINE = re.compile(
    r"^\s*([0-9a-f]+):\s+(?:(?:rex\.\w*|data16|lock|rep[a-z]*|notrack|bnd|cs|ds)\s+)*([a-z][a-z0-9.]*)\s*(.*)$"
)
LABEL = re.compile(r"^[0-9a-f]+ <(.+)>:$")
_SOURCE_NAME = re.compile(r"(\d+)(mwas?(?:_[A-Za-z0-9_]*)?)")


def in_avx2_namespace(mangled: str) -> bool:
    """fat_elf_avx2.in_avx2_namespace: a length-checked source name `mwa`,
    `mwas`, or `mwa_x` / `mwas_x` in the mangled name."""
    for m in _SOURCE_NAME.finditer(mangled):
        n = int(m.group(1))
        name = m.group(2)
        if len(name) >= n:
            ident = name[:n]
            if ident in ("mwa", "mwas") or ident.startswith(("mwa_", "mwas_")):
                return True
    return False


def parse_map(text: str) -> list[tuple[str, str, int, int, str]]:
    """Every input section the GNU ld map file places, as (output section,
    input section, address, size, file). A long input-section name wraps,
    its address, size and file on the next line."""
    out = []
    lines = text.splitlines()
    try:
        start = next(
            i
            for i, l in enumerate(lines)
            if l.startswith("Linker script and memory map")
        )
    except StopIteration:
        raise SystemExit("no memory map in the map file")
    cur = None
    pending = None
    for line in lines[start + 1 :]:
        if not line.strip():
            continue
        if not line[0].isspace():
            cur = line.split()[0]
            pending = None
            continue
        f = line.split()
        if line.startswith(" ") and not line.startswith("  "):
            if f[0].startswith("*"):
                pending = None
                continue
            if len(f) >= 4 and f[1].startswith("0x") and f[2].startswith("0x"):
                out.append((cur, f[0], int(f[1], 16), int(f[2], 16), " ".join(f[3:])))
                pending = None
            elif len(f) == 1:
                pending = f[0]
            continue
        if pending and len(f) >= 3 and f[0].startswith("0x") and f[1].startswith("0x"):
            out.append((cur, pending, int(f[0], 16), int(f[1], 16), " ".join(f[2:])))
        pending = None
    return out


def avx_instructions(disasm: str) -> list[tuple[str, str, str, str]]:
    """Every AVX-family instruction in `objdump -d --no-show-raw-insn` text,
    as (function, address, mnemonic, operands)."""
    hits = []
    fn = "?"
    for line in disasm.splitlines():
        m = LABEL.match(line)
        if m:
            fn = m.group(1)
            continue
        m = DISASM_LINE.match(line)
        if not m:
            continue
        addr, mnem, ops = m.groups()
        if (
            (mnem.startswith("v") and mnem not in NOT_VEX)
            or mnem in NON_V_AVX
            or AVX_REG.search(ops)
        ):
            hits.append((fn, addr, mnem, ops))
    return hits


def nm(path: Path, *flags: str) -> list[tuple[int | None, str, str]]:
    out = subprocess.run(
        ["nm", *flags, str(path)], capture_output=True, text=True, check=True
    ).stdout
    rows = []
    for line in out.splitlines():
        f = line.split()
        if len(f) == 3:
            rows.append((int(f[0], 16), f[1], f[2]))
        elif len(f) == 2:
            rows.append((None, f[0], f[1]))
    return rows


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    exe, mapfile, build = (Path(a) for a in argv)
    sections = parse_map(mapfile.read_text(errors="replace"))
    fail = 0

    # 1. start-up
    for out_sec, in_sec, addr, size, f in sections:
        if out_sec in STARTUP and size and AVX2_MEMBER in f:
            print(f"START-UP {out_sec}: {in_sec} {size:#x} bytes from the avx2 object")
            fail = 1
    startup = sum(s for o, _, _, s, _ in sections if o == ".init_array")
    deferred = [(i, s, f) for o, i, _, s, f in sections if o == DEFERRED and s]
    foreign = [d for d in deferred if AVX2_MEMBER not in d[2]]
    for i, s, f in foreign:
        print(f"DEFERRED {DEFERRED}: {i} {s:#x} bytes from {f}, not the avx2 object")
        fail = 1
    n_deferred = sum(s for _, s, _ in deferred) // 8
    if not n_deferred:
        print(
            f"DEFERRED: {DEFERRED} is empty: the avx2 copy has no initializer deferred"
        )
        fail = 1
    print(
        f"start-up: .init_array {startup // 8} entries, none avx2; {DEFERRED} {n_deferred} entries, all avx2"
    )
    env = {k: v for k, v in os.environ.items() if k != "MOMWIRE_FORCE_VARIANT"}
    env["MW_EXE_TIMES"] = "1"
    for forced, want in ((None, n_deferred), ("sse2", 0)):
        e = dict(env)
        if forced:
            e["MOMWIRE_FORCE_VARIANT"] = forced
        r = subprocess.run(
            [str(exe), "-version"], env=e, capture_output=True, text=True
        )
        m = re.search(r"avx2 initializers (\d+)", r.stderr)
        ran = int(m.group(1)) if m else 0
        simd = re.search(r"simd (\w+)", r.stderr)
        print(
            f"run ({'forced ' + forced if forced else 'picked by CPU'}): simd"
            f" {simd.group(1) if simd else '?'}, avx2 initializers run {ran}"
        )
        if r.returncode or ran != want:
            print(
                f"RUN: expected {want} avx2 initializers, ran {ran} (rc {r.returncode})"
            )
            fail = 1

    # 2. shared names
    member = build / "mw_avx2.o"
    defined = [(k, n) for _, k, n in nm(member, "--defined-only", "--extern-only")]
    shared = [
        (k, n)
        for k, n in defined
        if not n.startswith("mwa$") and not in_avx2_namespace(n)
    ]
    image = {n: a for a, _, n in nm(exe, "--defined-only") if a is not None}
    ranges = sorted((a, a + s, f) for _, _, a, s, f in sections if s)
    starts = [r[0] for r in ranges]

    def owner(addr: int) -> str:
        k = bisect.bisect_right(starts, addr) - 1
        if k >= 0 and ranges[k][0] <= addr < ranges[k][1]:
            return ranges[k][2]
        return "?"

    for kind, name in shared:
        if kind in "TtWi":
            print(f"SHARED function {name} ({kind}) kept its name in the avx2 object")
            fail = 1
            continue
        a = image.get(name)
        if a is None:
            continue
        who = owner(a)
        if who == "?":
            print(f"SHARED {name} ({kind}): no input section of the map holds it")
            fail = 1
        elif AVX2_MEMBER in who:
            print(
                f"SHARED {name} ({kind}): the image holds the avx2 object's definition"
            )
            fail = 1
    print(
        f"shared names: {len(shared)} data symbols the avx2 object shares, each the sse2 copy's in the image"
    )

    # 3. instructions
    objs = [
        p
        for p in sorted(build.joinpath("CMakeFiles").rglob("*.o"))
        if not any(part in ("mw_core_mwa.dir", "mw_core_mwas.dir") for part in p.parts)
    ]
    n_avx = 0
    for obj in objs:
        dis = subprocess.run(
            ["objdump", "-d", "--no-show-raw-insn", str(obj)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for fn, addr, mnem, ops in avx_instructions(dis)[:5]:
            print(f"AVX {obj.relative_to(build)} {fn} +{addr}: {mnem} {ops}")
        hits = len(avx_instructions(dis))
        n_avx += hits
    if n_avx:
        fail = 1
    print(
        f"instructions: {len(objs)} sse2/main objects, {n_avx} AVX-family instructions"
    )

    # 4. counts
    text_avx2 = sum(
        s for o, _, _, s, f in sections if o == ".text" and AVX2_MEMBER in f
    )
    text_all = sum(s for o, _, _, s, f in sections if o == ".text")
    print(
        f".text: {text_all} bytes, {text_avx2} of them the avx2 copy's ({100 * text_avx2 / max(text_all, 1):.1f} %)"
    )
    print("OK" if not fail else "FAIL")
    return fail


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
