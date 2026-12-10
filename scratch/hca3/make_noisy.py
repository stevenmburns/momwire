"""HCA3 C: copy an HCA1 table with a constant error delta*cm (phase pseudo-random
per leaf and surface) added to every leaf: each read moves by exactly delta in
the metric |dS|/|cm|. usage: make_noisy.py IN DELTA SEED OUT"""
import struct, sys
import numpy as np
F = 7e6; EPS0 = 8.8541878188e-12; MU0 = 1.25663706127e-6
K2 = 2 * np.pi * F / 299.8e6; OMEGA = K2 / np.sqrt(EPS0 * MU0); CM = OMEGA * MU0 / (4 * np.pi)
src, delta, seed, dst = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
b = bytearray(open(src, "rb").read())
f, split, n = struct.unpack("<iii", b[4:16]); o = 16
rng = np.random.default_rng(seed)
for _ in range(n):
    kind, a0, a1, b0, b1, pa, pb = struct.unpack("<iddddii", b[o:o + 44]); o += 44
    c = np.frombuffer(bytes(b[o:o + (pa + 1) * (pb + 1) * 64]), dtype=np.complex128).reshape(pa + 1, pb + 1, 4).copy()
    c[0, 0, :] += delta * CM * np.exp(2j * np.pi * rng.random(4))
    b[o:o + c.nbytes] = c.tobytes(); o += c.nbytes
open(dst, "wb").write(bytes(b))
