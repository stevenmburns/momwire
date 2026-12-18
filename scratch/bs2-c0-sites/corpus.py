"""Q5: `feed_break` across momwire's two printout corpora.

Step 1 (`census`): every bs2 case of the NEC-5 golden corpus and of the
stable-path corpus, rendered through the launcher entry with
MOMWIRE_X_FEED_BREAK unset and set to 1; every input impedance compared.

Step 2 (`ladder`): every NEC-4.2-dialect deck that moved, refined by 3 and 9
(and 27 where that stays within 3000 segments): each wire of more than one segment gets 3x its
segments, and a card addressing segment s addresses 3s - 1, the middle third
of s, whose centre is s's centre; a distributed load's range [a, b] becomes
[3a - 2, 3b]. A one-segment wire (a network's phantom) is left alone. A
3x refinement keeps every segment-centre feed at a segment centre, so the
ladder never moves a port. bs2 off and on, and sinusoidal, are rendered at
every rung; the decks are written out for licensed NEC-4.2.

    python corpus.py census OUT.json
    python corpus.py ladder CENSUS.json OUT.json DECKDIR
    python corpus.py nec5 CENSUS.json DECKDIR   # NEC-5 twins at 2/4/8/16x

Step 3 (`nec5`): a NEC-5-dialect twin of each moved single-wire deck, at
2, 4, 8 and 16 times its segments, so licensed NEC-5 feeds at a node where
the deck fed a segment centre (the same point). momwire's own NEC-5 seam
solves the twin in the split spelling, which `feed_break` on equals.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from common import input_z

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import golden_printouts as gp  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"


def render_all(deck_text, basis, dialect, on):
    from threadpoolctl import threadpool_limits

    from momwire.dropin.nec5 import _shell

    if on:
        os.environ["MOMWIRE_X_FEED_BREAK"] = "1"
    else:
        os.environ.pop("MOMWIRE_X_FEED_BREAK", None)
    below = sys.modules.get("momwire._sommerfeld_below")
    if below is not None:
        below.reset_sweep_state()
    try:
        with threadpool_limits(limits=1):
            text = _shell.render(deck_text, basis=basis, dialect=dialect)
    finally:
        os.environ.pop("MOMWIRE_X_FEED_BREAK", None)
    return [z for _t, _s, z in input_z(text)], text


def _cases():
    out = [(d, "nec5") for d in gp.DECKS]
    out += [(d, "nec5") for d in gp._NEC5_EXTRA_DECKS]
    out += [(d, dia) for d, dia, b in gp.STABLE_CASES if b == "bs2"]
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def census(out_path):
    res = {}
    for deck, dialect in _cases():
        text = (FIXTURES / deck).read_text(errors="replace")
        t = time.perf_counter()
        off, _ = render_all(text, "bs2", dialect, False)
        on, txt_on = render_all(text, "bs2", dialect, True)
        drift = max(
            (abs(a - b) / abs(a) for a, b in zip(off, on, strict=True)), default=0.0
        )
        res[f"{dialect}:{deck}"] = {
            "off": [[z.real, z.imag] for z in off],
            "on": [[z.real, z.imag] for z in on],
            "drift": drift,
            "stamp": txt_on.split("\n")[1] if txt_on.count("\n") else "",
        }
        print(
            f"{dialect} {deck} n={len(off)} drift={drift:.2e} "
            f"{time.perf_counter() - t:.1f}s",
            flush=True,
        )
        with open(out_path, "w") as fh:
            json.dump(res, fh, indent=1)


# --- refinement ------------------------------------------------------------


def _fields(line):
    head = line[:2]
    rest = line[2:].strip()
    toks = re.split(r"[,\s]+", rest) if rest else []
    return head, toks


def refine(text, k):
    """`text` with every multi-segment GW refined by `k` (odd), its cards
    re-addressed to the same points."""
    lines = text.splitlines()
    nseg = {}
    for ln in lines:
        h, t = _fields(ln)
        if h == "GW":
            nseg[int(t[0])] = int(t[1])
    single = len(nseg) == 1

    def seg(tag, s):
        if s <= 0:
            return s
        if tag == 0:
            # absolute numbering: only a one-wire deck is safe
            if not single:
                raise ValueError("tag 0 address on a multi-wire deck")
            tag = next(iter(nseg))
        if nseg.get(tag, 1) == 1:
            return s
        return k * s - (k - 1) // 2

    out = []
    for ln in lines:
        h, t = _fields(ln)
        if h == "GW" and int(t[1]) > 1:
            t[1] = str(int(t[1]) * k)
        elif h == "EX":
            t[2] = str(seg(int(t[1]), int(t[2])))
        elif h in ("TL", "NT"):
            t[1] = str(seg(int(t[0]), int(t[1])))
            t[3] = str(seg(int(t[2]), int(t[3])))
        elif h == "LD":
            typ, tag, a, b = int(t[0]), int(t[1]), int(t[2]), int(t[3])
            if typ in (2, 3, 5):
                if a > 0:
                    t[2] = str(seg(tag, a) - (k - 1) // 2)
                    t[3] = str(seg(tag, b if b else a) + (k - 1) // 2)
            elif a > 0:
                if b not in (0, a):
                    # a lumped range: one card per original segment centre
                    for s in range(a, b + 1):
                        tt = list(t)
                        tt[2] = tt[3] = str(seg(tag, s))
                        out.append("LD " + ",".join(tt))
                    continue
                t[2] = str(seg(tag, a))
                t[3] = t[2] if b else "0"
        else:
            out.append(ln)
            continue
        out.append(h + " " + ",".join(t))
    return "\n".join(out) + "\n"


def ladder(census_path, out_path, deck_dir):
    moved = {
        key: v
        for key, v in json.loads(Path(census_path).read_text()).items()
        if v["drift"] > 1e-12 and key.startswith("nec4:")
    }
    deck_dir = Path(deck_dir)
    deck_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for key in sorted(moved):
        deck = key.split(":", 1)[1]
        text = (FIXTURES / deck).read_text(errors="replace")
        n_seg = sum(
            int(_fields(ln)[1][1]) for ln in text.splitlines() if ln.startswith("GW")
        )
        ks = (1, 3, 9, 27) if 27 * n_seg <= 3000 else (1, 3, 9)
        stem = Path(deck).stem
        for k in ks:
            try:
                rt = refine(text, k)
            except ValueError as exc:
                print(key, "skip", exc)
                break
            (deck_dir / f"n42_{stem}_x{k}.nec").write_text(rt)
            row = {}
            for label, basis, on in (
                ("off", "bs2", False),
                ("on", "bs2", True),
                ("sin", "sinusoidal", False),
            ):
                t = time.perf_counter()
                zs, txt = render_all(rt, basis, "nec4", on)
                row[label] = [[z.real, z.imag] for z in zs]
                if not zs:
                    row[label + "_err"] = txt[-400:]
                print(
                    key, k, label, zs[:1], f"{time.perf_counter() - t:.1f}s", flush=True
                )
            res.setdefault(key, {})[str(k)] = row
            with open(out_path, "w") as fh:
                json.dump(res, fh, indent=1)


def nec5_twin(text, k):
    """A one-GW, one-EX NEC-4.2 deck in the NEC-5 dialect at `k` (even)
    times its segments, every segment-centre address moved to the node at
    that centre (node k(s - 1) + k/2); None for a deck outside that shape
    (a network, a second wire or source, a ground other than free space or
    GN 1)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    heads = [_fields(ln)[0] for ln in lines]
    if heads.count("GW") != 1 or heads.count("EX") != 1:
        return None
    if any(h in ("TL", "NT", "GD", "NE", "NH") for h in heads):
        return None
    out = []
    for ln in lines:
        h, t = _fields(ln)
        if h in ("CM", "CE", "FR", "EN", "GE", "PQ", "RP", "XQ"):
            out.append(ln if h != "XQ" else "XQ 0")
        elif h == "GN":
            if t[0] not in ("-1", "1"):
                return None
            out.append(ln)
        elif h == "GW":
            t[1] = str(int(t[1]) * k)
            out.append("GW " + ",".join(t))
        elif h == "EX":
            node = k * (int(t[2]) - 1) + k // 2
            out.append(f"EX 4,{t[1]},{node},0,{t[4]},{t[5] if len(t) > 5 else '0.'}")
        elif h == "LD":
            typ, a, b = int(t[0]), int(t[2]), int(t[3])
            if typ == 5:
                t[2], t[3] = str(k * (a - 1) + 1), str(k * b)
                out.append("LD " + ",".join(t))
            elif b in (0, a) and a > 0:
                t[2], t[3] = str(k * (a - 1) + k // 2), "0"
                out.append("LD " + ",".join(t))
            else:
                return None
        else:
            return None
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    np.seterr(all="ignore")
    if sys.argv[1] == "census":
        census(sys.argv[2])
    elif sys.argv[1] == "nec5":
        d = Path(sys.argv[3])
        d.mkdir(parents=True, exist_ok=True)
        for key, v in json.loads(Path(sys.argv[2]).read_text()).items():
            if v["drift"] <= 1e-12 or not key.startswith("nec4:"):
                continue
            deck = key.split(":", 1)[1]
            text = (FIXTURES / deck).read_text(errors="replace")
            for k in (2, 4, 8, 16):
                twin = nec5_twin(text, k)
                if twin is None:
                    break
                (d / f"n5_{Path(deck).stem}_x{k}.nec").write_text(twin)
    else:
        ladder(sys.argv[2], sys.argv[3], sys.argv[4])
