"""S with the source next to the node (#1140's lever: a feed 25 mm above
its node), point-only and one-scalar knobs, momwire bs2 only."""

import decks
import engines

for soil in ("A", "poor"):
    for a_s, seg_v, h_v, freq, n_stub, depth in [
        (0.02, 100, 5.0, 14.0, 1, 0.1),
        (0.02, 200, 5.0, 14.0, 4, 0.1),
        (0.01, 200, 10.5, 7.1, 6, 0.3),
        (0.01, 420, 10.5, 7.1, 12, 0.3),
    ]:
        a_r = a_s / 8
        t = decks.deck(
            a_v=a_s,
            a_s=a_s,
            a_r=a_r,
            n_stub=n_stub,
            depth=depth,
            soil=soil,
            seg_v=seg_v,
            h_v=h_v,
            freq=freq,
            feed_seg=1,
        )
        zn = engines.z_momwire(t, a_below=a_s)
        zf = engines.z_momwire(t, a_below=a_r)
        zns = engines.z_momwire(t, a_below=a_s, scalar=True)
        zfs = engines.z_momwire(t, a_below=a_r, scalar=True)
        print(
            f"soil={soil} a_s={a_s} seg_v={seg_v} f={freq} h_v/a={h_v / seg_v / a_s:.2f} stub h/a={depth / n_stub / a_s:.2f} "
            f"Z={zn:.3f} S_point={abs(zn - zf):.4f} S_scalar={abs(zns - zfs):.4f}",
            flush=True,
        )
