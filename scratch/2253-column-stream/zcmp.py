"""momwire#2253: zgate.sh's results, base against head.

    zcmp.py RESULTS_DIR

Z sha1 and Zin per deck and variant (repro.jsonl, d2237.jsonl), then
deck_probe's per-call cache counters (probe_*.jsonl): hits, misses,
evictions, entries and bytes must be equal call for call; fresh_peak and
dropped are what the change moves.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

COUNTERS = (
    "columns",
    "far",
    "keys",
    "shared",
    "misses",
    "hits",
    "evictions",
    "entries",
    "bytes",
)


def main():
    d = Path(sys.argv[1])
    bad = 0
    for name in ("repro.jsonl", "d2237.jsonl"):
        runs = defaultdict(dict)
        for line in (d / name).read_text().splitlines():
            r = json.loads(line)
            build, variant = r["tag"].split("/")[:2]
            if name == "repro.jsonl":
                deck = r["tag"].split("/", 2)[2]
            else:
                deck = f"{r['kind']} {r['N']} d{r['digits']} r{r['r_soil']}"
            runs[(variant, deck)][build] = (r["Zsha"], r["zin"])
        for (variant, deck), x in sorted(runs.items()):
            same = x.get("base") == x.get("head")
            bad += not same
            print(f"{name:12s} {variant} {deck:36s} Z {'SAME' if same else 'DIFF'}")
    for f in sorted(d.glob("probe_base_*.jsonl")):
        g = d / f.name.replace("probe_base_", "probe_head_")
        a = [json.loads(x) for x in f.read_text().splitlines()]
        b = [json.loads(x) for x in g.read_text().splitlines()]
        ca = [tuple(r[k] for k in COUNTERS) for r in a if not r.get("summary")]
        cb = [tuple(r[k] for k in COUNTERS) for r in b if not r.get("summary")]
        same = ca == cb
        bad += not same
        sa, sb = a[-1], b[-1]
        print(
            f"{f.stem[11:]:22s} calls {len(ca)} counters {'SAME' if same else 'DIFF'}; "
            f"misses {sa['misses']} hits {sa['hits']} evictions {sa['evictions']}; "
            f"fresh_peak {sa['fresh_peak'] / 2**20:.1f} -> {sb['fresh_peak'] / 2**20:.1f} MiB, "
            f"dropped {sa['dropped']} -> {sb['dropped']}, "
            f"peak RSS {sa['peak_rss_mb']} -> {sb['peak_rss_mb']} MB"
        )
    print(f"{bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
