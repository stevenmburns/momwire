# momwire#2121: far pairs inside the pair_reuse reduction — not built

Skylake, 2026-12-06, 4 threads, branch `perf/sin-far-b12` at 1a7f9c48 (#2124
rebased, #2122). Deck: `../2082-sin-far-b12/whip.nec` (an invented tapered
whip, 4392 segments over PEC; `whip_free.nec` the same in free space), one
frequency, 28 MHz. `../2082-sin-far-b12/reuse_profile.py`, pair_reuse on.

## Where the reuse route's fill time goes

| deck | far | census (once per geometry) | class + near evaluation (kernel calls) | gather + reduction (`reduce_band`) |
|---|---|---|---|---|
| whip, PEC | off | 1.754 s | 0.045 s (296 calls) | 0.270 s |
| whip, PEC | on | 1.739 s | 0.042 s (296 calls) | 0.278 s |
| whip, free | off | 0.814 s | 0.033 s (285 calls) | 0.137 s |
| whip, free | on | 0.816 s | 0.035 s (285 calls) | 0.123 s |

Classes: 19,289,664 pairs in 15,109 direct classes (+ 18,474 image), 35,466
near pairs.

## Why the premise does not carry over

In the fused fill (#2082 step 1) a far pair cost the exact kernel (n_qp + 2
sincos and the closed forms) and lumping it cut that to one sincos. In the
reuse route a far pair already costs no kernel evaluation of its own: it is a
class-map entry and a gather. Its class is evaluated once, and with
`nec2_far_approx` on that evaluation is already the lumped kernel
(`sinusoidal_field_tensor_far`, the 296 calls above). All the kernel work the
route does, far and near, is 0.04 s a frequency here; the approximation
changes it by a few ms, which is the issue's "no faster than reuse alone".

Lumping the far pairs inside `reduce_band` would replace a gather (a 4-byte
class index and a 48-byte value) with a per-pair evaluation (a square root, a
division, a sincos and ~40 flops), so the reduction gets slower, not faster;
and the class map still holds the far pairs unless the census also learns to
skip them, which touches the shared census (`_pair_reuse_core.h`, used by the
bs2 and razor2p reuse too), the plan cache key, `scatter` and verify. Its
gate as written, "equal to the reuse route's two-pass far evaluation", also
cannot be met to the bit: a pair lumped at its own geometry is not its class
representative's value (that difference is the reuse's own ~1e-12).

So no change is made under #2121. If the reuse route's far cost is to fall,
the lever is the census (classes for far pairs need only the lumped dipole's
four scalars, so far pairs could key far more coarsely), which is a reuse
accuracy decision, not a kernel refactor.
