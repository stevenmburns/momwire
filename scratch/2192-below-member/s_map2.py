"""S against the above-side node mesh: the vertical's segment count."""

import decks
import engines

for soil in ("A", "poor"):
    for a_s, seg_v in [(0.02, 40), (0.02, 100), (0.02, 200), (0.03, 200), (0.04, 200)]:
        a_r = a_s / 8
        t = decks.deck(
            a_v=a_s,
            a_s=a_s,
            a_r=a_r,
            n_stub=2,
            depth=0.1,
            soil=soil,
            seg_v=seg_v,
            feed_seg=seg_v // 10,
        )
        zn = engines.z_momwire(t, a_below=a_s)
        zf = engines.z_momwire(t, a_below=a_r)
        print(
            f"soil={soil} a_s={a_s} seg_v={seg_v} h_v/a={5.0 / seg_v / a_s:.2f} "
            f"Z_node={zn:.4f} Z_far={zf:.4f} S={abs(zn - zf):.4f}",
            flush=True,
        )
