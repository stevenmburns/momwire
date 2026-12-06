# B12: #2124 rebased (momwire#2082 step 1), and its gates

Skylake, 2026-12-06. Branch `perf/sin-far-b12`: #2124's three commits
(`sin-far-fused-2082` at 25baab1e) rebased onto origin/main a26ecbe9, 294
commits on. Base = origin/main built in its own worktree; head = this branch.
Every run at 4 threads on a shared box (load 5 to 9 on 8 cores), so timings
are paired and interleaved, a fresh process per cell (`timing.sh`).

## The rebase

No textual conflict: main's 294 commits touched `sinusoidal.py` (mixed_lu,
pair_reuse's allowance and advisories, rotsym, the sector route) but none of
the lines #2124 changed, and none of its other files. Semantically checked:
`_assemble_Z_filled`'s gate, `_far_range_m` and `_far_suspended` are as #2124
left them, and the 261 tests #2124 named pass unchanged.

Found on the way: #2124's `far_source_tables` was spelled with GCC's
`__attribute__((noinline))` and no MSVC alternative; #2122's commit replaces
it with a portable macro.

## Gates

`fingerprint.py` (53 invented cases; see its docstring), base against head:
53/53 Z and Zin bytes equal, far on included: the fused far route on head is
byte-equal to the two-pass far route on base, as #2124 claimed.

`drift.py`, |dZin|/|Zin| far on against off, worst per group:

| decks | range | worst |
|---|---|---|
| 124 segments, 3 wires, free / PEC / Fresnel / Sommerfeld, both kernels | default (1 wavelength) | 6.1e-5 (PEC) |
| the same | KH 0.3 | **5.94e-4 (PEC, extended kernel)** |
| 480-segment array, free / PEC | default / KH 0.3 | 2.3e-5 / 2.5e-4 |
| the whip, 14 and 28 MHz, free / PEC / Fresnel | default | 9.4e-10 |

All inside the registry's 1e-3. (The whip's own drift is tiny because its
|Zin| is tens of kilohms at these frequencies.)

## Timing: the whip over PEC (`whip.nec`, 4392 segments), fill only

`B12_FILL_ONLY=1 timing.sh ... 14.0`, medians of the fill's seconds:

| cell | reps | base | head |
|---|---|---|---|
| far off | 9 paired | 2.023 | 1.985 (paired median head - base +0.034 s, spread +-0.26) |
| far on | 5 | 1.13 | **0.69** |

Far off is the same route at the same bits (Z hash equal, 9c3b8a63...), not
slower within the box's noise. Far on: the fill stays fused, -39 %.

Whole runs (`timing.sh`, solve included, 14 and 28 MHz, 3 reps): far off base
8.39 s / head 7.02 s, far on base 7.63 s / head 6.31 s; Z hashes base = head
in both.

pair_reuse with far on is unchanged by this step (the reuse route serves the
fill); see `../2121-far-reuse/NOTES.md`.
