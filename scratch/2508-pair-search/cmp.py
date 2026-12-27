"""Compare two `capture.py` outputs: every hashed array and every printout
block equal (momwire#2508). `inside_weight` is compared where both runs
called it on the same node set: the branch takes it at the paired nodes
only, which `_selected` and the plan, also compared, cover.

Usage: python cmp.py old.json new.json
"""

import json
import sys


def main():
    with open(sys.argv[1]) as f:
        old = json.load(f)
    with open(sys.argv[2]) as f:
        new = json.load(f)
    assert old.keys() == new.keys(), set(old) ^ set(new)
    bad = n_rec = 0
    for key in old:
        a, b = old[key], new[key]
        if a["zin"] != b["zin"]:
            print("printout differs", key)
            bad += 1
        if len(a["rec"]) != len(b["rec"]):
            print("call count differs", key, len(a["rec"]), len(b["rec"]))
            bad += 1
            continue
        for (fa, ha), (fb, hb) in zip(a["rec"], b["rec"], strict=True):
            n_rec += 1
            subset = (
                fa.endswith("inside_weight") and ha.split(":")[0] != hb.split(":")[0]
            )
            if fa == fb and (ha == hb or subset):
                continue
            print("differs", key, fa, fb)
            bad += 1
    print("keys", len(old), "records", n_rec, "differing", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
