"""merge HCA1 tables of one family (leaves concatenated): merge_tables.py OUT IN1 IN2 ..."""
import struct, sys
out, ins = sys.argv[1], sys.argv[2:]
leaves = []; fam = split = None
for p in ins:
    b = open(p, "rb").read()
    assert b[:4] == b"HCA1"
    f, sp, n = struct.unpack("<iii", b[4:16])
    fam = f if fam is None else fam; split = sp if split is None else split
    assert f == fam
    o = 16
    for _ in range(n):
        kind, a0, a1, b0, b1, pa, pb = struct.unpack("<iddddii", b[o:o + 44]); o += 44
        nc = (pa + 1) * (pb + 1) * 4 * 16
        leaves.append(b[o - 44:o + nc]); o += nc
    assert o == len(b)
with open(out, "wb") as fh:
    fh.write(b"HCA1" + struct.pack("<iii", fam, split, len(leaves)))
    for L in leaves: fh.write(L)
print(out, len(leaves), "leaves")
