# momwire#1905 items 2 and 3a, byte-identical

Skylake, 2026-12-06, 4 threads, the box shared (load 5 to 9 on 8 cores
throughout, so single runs move by +-15 %; every comparison below is paired and
interleaved, base = origin/main a26ecbe9 built in its own worktree, head =
`perf/sin-far-b12`). Decks: `../2082-sin-far-b12/whip*.nec`, an invented
tapered whip (3 x 1464 segments, radii 2 / 1.5 / 1 mm), at 14 MHz.

## Item 3a: one noinline sincos in the NEC-4 kernel

`s_sincos` replaces each `s_sin(x)` + `s_cos(x)` pair on one argument in
`_sinusoidal_nec4_core.cpp` (the source table, the two end phases per pair,
the quadrature half-phases, the axis cap's and the far-field term's phases):
glibc's `sincos` reduces the argument once.

Bit-equality is glibc's, so it was measured, not assumed: `check_sincos.c`
(glibc 2.39 here) compares `sincos` with `sin` and `cos` through volatile
pointers over 4e7 arguments at 16 scales from 1e-8 to 1e15 plus three points
per binade: 0 differ. Off glibc (MSVC, MinGW, macOS) `s_sincos` is the two
separate calls, the same bits as before.

`nec4_kernel_time.py`, the kernel's own seconds inside one fill of the whip
read as NEC-4.2 (its radius-step junctions make the NEC-4 kernel live), 5
interleaved pairs:

| | kernel s (median) | fill s (median) | Z |
|---|---|---|---|
| base | 2.558 | 2.844 | 03e33f85... |
| head | 2.150 | 2.452 | 03e33f85... (equal) |

-16 % of the kernel, every pair the same direction. The issue's estimate was
-35 to -40 %; on this glibc the shared reduction is a smaller part of a
sin + cos than that assumed.

## Item 2: a per-row observer radius

`a_rows` on `sinusoidal_field_tensor`, `_refl`, `_ek`, `_ek_refl`. Where the
fused fill (#2069) serves the deck (free space, PEC) it already took one; the
gain is on the two-pass band: the whip over a reflection-coefficient ground
(`whip_fresnel.nec`), fill only, 5 interleaved pairs:

| | fill s (median) | runs |
|---|---|---|
| base | 2.86 | 3.02 3.04 3.11 3.06 3.00 (wall) |
| head | 2.55 | 2.69 2.71 2.81 2.73 2.70 (wall) |

-0.31 s a frequency: three radii means three calls each for the direct and the
image block, and a concatenate of three N x N complex tensors per block
(about 0.9 GB of copies at N = 4392). Z equal.

## Byte identity

`../2082-sin-far-b12/fingerprint.py`, 53 cases (NEC-4 junction decks in free
space, over PEC and Sommerfeld; mixed radii on every ground, both routes):
53/53 equal to the previous commit (avx2) and to origin/main (sse2). The
whip's own Z hashes above are base = head.
