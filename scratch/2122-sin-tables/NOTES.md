# momwire#2122: the per-segment sin/cos(kH) tables, one compiled copy

Skylake (i7-6700K class, GCC 13.3, glibc 2.39), 2026-12-06, branch
`perf/sin-far-b12` on origin/main a26ecbe9 with #2124 rebased (c8a874fc).

## Where the pattern lived

`grep "sin(k \* H"` over `src/momwire/*.cpp`, and which of the copies a
bit-equality claim between two routes rests on:

| site | routes that must agree | before |
|---|---|---|
| `_sinusoidal_core.cpp` `sinusoidal_field_tensor_impl` | two-pass tensor = fused fill (#2069) | inlined loop |
| `_sinusoidal_core.cpp` `sinusoidal_field_tensor_ek_impl` | two-pass EK tensor = fused fill's EK branch | inlined loop |
| `_sinusoidal_core.cpp` `sinusoidal_fill_rows`, both branches | (the other side of the two rows above) | inlined loops |
| `_sinusoidal_far_core.cpp` `far_impl`, `sinusoidal_fill_rows_far` | two-pass far = fused far (#2082) | `far_source_tables` (#2124's fix, `__attribute__` only: no MSVC spelling) |
| `_sinusoidal_far_core.cpp` `overlay_impl` (sin only) | none across routes (EK far pairs) | inlined loop |
| `_sinusoidal_nec4_core.cpp` | none: one caller, scalar `s_sin` by design | n/a |
| `_sinusoidal_galerkin_core.cpp` | one caller (sinusoidal-Galerkin) | left |
| `_sinusoidal_fill_core.cpp` (the exe) | exe = Python, held by the exe gates | left (its own expressions) |

## What each inlined copy compiled to (before)

`calls.py` (objdump -dr, sin/cos relocations per function) on the avx2 object:

- reduced kernel's table: vectorized in all three copies (one `_ZGVdN4v_sin`
  and `_ZGVdN4v_cos` each, scalar libm on the N mod 4 tail);
- EK table (which also loads src_a and the end codes): scalar in all three.

So the copies agreed on this build; nothing named that they must. The sse2
object calls scalar sin/cos everywhere (no libmvec at -msse2 here).

## The change

`sin_source_tables` and `ek_source_tables`, out of line (noinline, external
linkage) in `_sinusoidal_core.cpp`, declared in `_sinusoidal_core.h`; every
copy above (except the single-caller ones) calls them. The EK one calls libm
through noinline `ek_sin` / `ek_cos`, which pins the scalar choice instead of
leaving it to the vectorizer. They are two functions, not one, because one
shared table would move one family by the libmvec/libm difference.

After: `sin_source_tables` has the one `_ZGVdN4v_sin`/`cos` pair, `ek_sin` /
`ek_cos` one scalar call each, and no other function in either object calls a
table sin/cos.

## Gates

- Byte identity, `../2082-sin-far-b12/fingerprint.py` (53 cases: free / PEC /
  Fresnel / Sommerfeld x reduced / EK x fused / two-pass x far off / on, NEC-4
  junction decks, pair_reuse on/off on a 480-segment array), item 1 head vs
  this commit: 53/53 Z and Zin bytes equal (avx2); base (origin/main) vs this
  commit under `MOMWIRE_FORCE_VARIANT=sse2`: 53/53 equal.
- `tests/test_sin*.py`, `*sinusoid*.py`, `test_nec2_far_approx.py`,
  `test_stable_path_tripwire.py`, `test_accel_header_deps.py`: 1376 passed,
  5 skipped (-n 4).

No caller moved, so there is no ulp to report: on this compiler every copy
had made the same choice. The fix is that it no longer has to.
