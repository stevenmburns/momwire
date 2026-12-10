"""The momwire#2316 timing matrices, one line per deck x configuration: the
fastest run's wall time (the solve; `build` is the construction, where the
sector map and the decline are read), its fill split into the crossing
serve and the rest, the factor, the crossing_cheb route, what the route
served, and |dY|/|Y| against the same deck's default solve.

Usage: python summarise.py MATRIX.jsonl...
"""

import collections
import json
import sys

CROSS = ("cheb_serve", "cross_blocks", "self_completions", "axis_data")
CFGS = ("off", "rot", "partial", "rot_old", "partial_old", "nocheb")

runs = collections.defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        runs[(r["deck"][:-4], r["cfg"])].append(r)
decks = list(dict.fromkeys(d for d, _ in runs))
for d in decks:
    off = runs.get((d, "off"))
    y0 = complex(off[0]["y"][0]) if off else None
    for c in CFGS:
        v = runs.get((d, c))
        if not v:
            continue
        b = min(v, key=lambda r: r["wall_s"])
        y = complex(b["y"][0])
        cross = sum(b.get(k, 0) for k in CROSS)
        sec = b["sector"]
        if sec and sec["declined"]:
            what = "declined"
        elif sec:
            what = f"{sec['n_sectors']} {sec['group'] or 'sectors'}"
        else:
            what = "dense"
        rel = abs(y - y0) / abs(y0) if y0 else float("nan")
        print(
            f"{d:5s} {c:12s} wall {b['wall_s']:6.3f} build {b.get('build_s', 0):.3f} "
            f"fill {b['fill_s']:6.3f} factor {b['factor_s']:.4f} cross {cross:6.3f} "
            f"rest {b['fill_s'] - cross:6.3f} {str(b['cheb_route']):14s} {what:10s} "
            f"dY/Y {rel:.1e} {'bit=off' if y == y0 else ''}"
        )
