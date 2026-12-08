"""The default census against the off runs (B1 off) and the on / forced-on
runs: which decks are bit-identical to off, which to B1."""

import json
from collections import defaultdict


def load(path):
    out = defaultdict(dict)
    for line in open(path):
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        key = d.get("path", d["deck"])
        if key.startswith("decks/") is False and "/" not in key:
            key = "decks/" + key
        key = key.replace("../../", "")
        out[key][d["mode"]] = d
    return out


runs = defaultdict(dict)
for p in [
    "runs/classes.jsonl",
    "runs/fix_b1.jsonl",
    "runs/forced.jsonl",
    "runs/census_off.jsonl",
    "runs/census_default.jsonl",
]:
    for k, v in load(p).items():
        for m, d in v.items():
            if p.endswith("census_off.jsonl"):
                m = "off_stale"
            runs[k.replace("tdecks/", "tdecks/")][m] = d


def same(a, b):
    return a is not None and b is not None and a["y"] == b["y"]


def rel(a, b):
    za, zb = complex(*a["z"][0]), complex(*b["z"][0])
    return abs(za - zb) / abs(zb)


cnt = defaultdict(int)
for k in sorted(runs):
    r = runs[k]
    d = r.get("default")
    if d is None:
        continue
    off = r.get("off") or r.get("off_stale")
    on = r.get("on") or r.get("on+force")
    if on is None:  # the fix_b1 runs carry the deck name only
        on = runs.get("decks/" + k.rsplit("/", 1)[-1], {}).get("on")
    b1 = d["routes"]["b1"]
    if not d["z"]:
        cls = "no Z (refusal)"
    elif b1 == 0:
        cls = (
            "default == off"
            if same(d, off)
            else ("NO OFF RUN" if off is None else "DEFAULT != OFF")
        )
    else:
        if same(d, on):
            cls = "B1, == on (bitwise)"
        elif on is not None:
            cls = f"B1, vs on {rel(d, on):.1e}"
        else:
            cls = "B1, no on run"
    cnt[cls.split(",")[0] if cls.startswith("B1") else cls] += 1
    extra = (
        f"  off->default {rel(d, off):.1e}"
        if (off and d["z"] and off["z"] and b1)
        else ""
    )
    print(f"{k:70s} b1={b1} {cls}{extra}")
print(dict(cnt))
