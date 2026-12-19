import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import parse


def kinds(nec):
    ks = []
    for line in open(nec):
        if line.startswith("EX"):
            p = line[2:].replace(",", " ").split()
            ks.append(int(p[0]))
    return ks


for out in sorted(sys.argv[1:]):
    conn, src, b = parse(out)
    nec = out[:-4] + ".nec"
    ks = kinds(nec)
    pts = {(t, s) for t, s, _ in conn}
    pin, rad, wl = b["INPUT POWER"], b["RADIATED POWER"], b["WIRE LOSS"]
    nl_eff = pin - wl - rad
    sc = sum(p for *_, p in conn)
    best = None
    for mask in itertools.product((0, 1), repeat=len(src)):
        nl = pin - sc - sum(m * p for m, (_, _, p) in zip(mask, src))
        err = abs(nl - nl_eff) / max(pin, 1e-30)
        if best is None or err < best[0]:
            best = (err, mask)
    lab = " ".join(
        f"EX{k}{'@net' if (t, s) in pts else '@off'}:{'S' if m else '-'}"
        for k, (t, s, p), m in zip(ks, src, best[1])
    )
    nlp = b["NETWORK LOSS"]
    print(
        f"{out[:-4].split('/')[-1]:34s} err={best[0]:.1e} NLprinted={'%.3e' % nlp if nlp is not None else 'none':10s} NLeff={nl_eff:+.3e} | {lab}"
    )
