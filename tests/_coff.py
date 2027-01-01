"""A minimal x86-64 COFF object writer: the section, COMDAT and symbol shapes
MinGW-w64 gcc emits, for tests of the PE fat link (momwire#2277) on a machine
with no MinGW compiler. GNU binutils' PE targets read what it writes."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

ADDR64, ADDR32NB, REL32, SECREL = 1, 3, 4, 11
TEXT = 0x60000020  # code, execute, read
RDATA = 0x40000040  # initialized data, read
DATA = 0xC0000040  # initialized data, read, write
BSS = 0xC0000080  # uninitialized data, read, write
_COMDAT = 0x1000
_NRELOC_OVFL = 0x01000000


@dataclass
class Section:
    name: str
    data: bytes = b""
    flags: int = TEXT
    comdat: bool = False  # `.linkonce discard`: GNU ld folds it by name
    align: int = 16
    size: int = 0  # of a BSS section
    symbols: list[tuple[str, int, bool]] = field(default_factory=list)
    """(name, offset, external)"""
    relocs: list[tuple[int, str, int]] = field(default_factory=list)
    """(offset, symbol, type); the addend is in the data, as PE has it"""


def write_object(
    path: Path, sections: list[Section], commons: tuple[tuple[str, int], ...] = ()
) -> None:
    """`commons`: (name, size) of each common symbol."""
    strings = bytearray(b"\0\0\0\0")

    def long_name(name: str) -> int:
        at = len(strings)
        strings.extend(name.encode() + b"\0")
        return at

    def symbol(name: str, value: int, sec: int, cls: int, aux: bytes = b"") -> bytes:
        raw = name.encode()
        head = (
            raw.ljust(8, b"\0")
            if len(raw) <= 8
            else struct.pack("<II", 0, long_name(name))
        )
        return head + struct.pack("<IhHBB", value, sec, 0, cls, len(aux) // 18) + aux

    symtab: list[bytes] = []
    index: dict[str, int] = {}
    count = 0

    def add(name: str, entry: bytes) -> None:
        nonlocal count
        index[name] = count
        count += len(entry) // 18
        symtab.append(entry)

    # each section's own symbol first, then its symbols (the COMDAT's among
    # them), then what is only referenced
    for i, s in enumerate(sections, 1):
        n = len(s.data) or s.size
        aux = struct.pack(
            "<IHHIHB3x", n, min(len(s.relocs), 0xFFFF), 0, 0, 0, 2 if s.comdat else 0
        )
        add(s.name, symbol(s.name, 0, i, 3, aux))
        for name, off, external in s.symbols:
            add(name, symbol(name, off, i, 2 if external else 3))
    for name, size in commons:
        add(name, symbol(name, size, 0, 2))
    for s in sections:
        for _, name, _ in s.relocs:
            if name not in index:
                add(name, symbol(name, 0, 0, 2))

    at = 20 + 40 * len(sections)
    headers, bodies = [], []
    for s in sections:
        raw = s.name.encode()
        name = raw if len(raw) <= 8 else b"/%d" % long_name(s.name)
        flags = s.flags | (s.align.bit_length() << 20) | (_COMDAT if s.comdat else 0)
        relocs = [struct.pack("<IIH", o, index[n], t) for o, n, t in s.relocs]
        nreloc = len(relocs)
        if nreloc >= 0xFFFF:
            relocs.insert(0, struct.pack("<IIH", nreloc + 1, 0, 0))
            nreloc, flags = 0xFFFF, flags | _NRELOC_OVFL
        body = s.data + b"".join(relocs)
        headers.append(
            name.ljust(8, b"\0")
            + struct.pack(
                "<IIIIIIHHI",
                0,
                0,
                len(s.data) or s.size,
                at if s.data else 0,
                at + len(s.data) if relocs else 0,
                0,
                nreloc,
                0,
                flags,
            )
        )
        bodies.append(body)
        at += len(body)
    strings[:4] = struct.pack("<I", len(strings))
    path.write_bytes(
        struct.pack("<HHIIIHH", 0x8664, len(sections), 0, at, count, 0, 4)
        + b"".join(headers)
        + b"".join(bodies)
        + b"".join(symtab)
        + bytes(strings)
    )
