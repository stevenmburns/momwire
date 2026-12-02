"""Invented detached decks for momwire#2214. r12's end feed makes a poor
convergence gauge (its Z diverges under refinement with or without the
buried wire, `controls/`), so the ladder is centre-fed: a wire 2 m up, fed
at its centre segment, over a separate 5 m wire 0.3 m deep, 1 m to the side
and centred under the feed; soil 13 / 0.005; GE -1. The above wire's length is
solved so the farthest above/below END pair sits at `target` free-space
wavelengths (the quadrature nodes sit just inside it). 1.97 is in the band
(1.953, 2] whose bucket the old cap clamped, the byte-identity edge case.
Each deck gets a no-buried control."""

import math
import pathlib

C0 = 299792458.0
HERE = pathlib.Path(__file__).resolve().parent
for f in (7.1e6, 28.4e6):
    lam = C0 / f
    for target in (1.9, 1.97, 3.0, 5.0, 7.8, 8.3):
        L = round(2 * (math.sqrt((target * lam) ** 2 - 1.0 - 2.3**2) - 2.5), 2)
        nseg = 2 * int(round(L / lam * 10)) + 1
        mid = L / 2
        name = f"d{f / 1e6:g}_{str(target).replace('.', 'p')}"
        head = (
            f"CM {f / 1e6:g} MHz: {L} m wire 2 m up, centre-fed, over a detached "
            f"buried wire ({target} wl)\nCE\nGW 1,{nseg},0,0,2,{L},0,2,0.001\n"
        )
        buried = f"GW 2,5,{mid - 2.5:.2f},1,-0.3,{mid + 2.5:.2f},1,-0.3,0.001\n"
        tail = (
            f"GE -1\nFR 0,1,0,0,{f / 1e6:g}\nGN 2,0,0,0,13.,.005\n"
            f"EX 0,1,{nseg // 2 + 1},0,1.,0.\nXQ 0\nEN\n"
        )
        (HERE / "decks" / f"{name}.nec").write_text(head + buried + tail)
        (HERE / "controls" / f"{name}_noburied.nec").write_text(head + tail)
        print(name, L, nseg)
