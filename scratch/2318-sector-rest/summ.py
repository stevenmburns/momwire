"""Table prof2318.py output (momwire#2318). Usage: summ.py JSONL"""

import json
import sys

B = {
    "plan_buried (own)": ["plan_buried"],
    "plan: serve_plan": ["plan.serve_plan"],
    "plan: below pairs+same_wire+raised": [
        "plan.below_pairs",
        "plan.same_wire",
        "plan.raised_nodes",
    ],
    "plan: nodes/junctions/refuse": [
        "plan.nodes",
        "plan.remainder_nodes",
        "plan.crossing_junctions",
        "plan.refuse",
    ],
    "direct+image (4 windowed)": ["dir_below", "dir_above", "img_above", "img_below"],
    "above remainder (grid+block+B1)": [
        "somm_grid",
        "above_grid",
        "fg_proj",
        "fg_proj_aa",
        "b1_rule",
        "b1_pair_entries",
        "b1_pair_correction",
        "b1_remainder",
    ],
    "below/below remainder (grid+block)": ["grid_below", "fg_proj_bb"],
    "below pair correction": ["below_pair_correction"],
    "crossing serve (cheb table)": ["cross_cheb_serve"],
    "crossing serve (python per-pair)": [
        "cross_axis_data",
        "cross_block",
        "cross_self",
    ],
    "crossing context/warn": ["cross_context", "cross_warn"],
    "routing glue/loading/rows": [
        "Z_other",
        "loading",
        "basis_rows",
        "observer_rows",
        "sector_fill_other",
    ],
    "solve etc (outside fill)": ["render_other"],
}

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
decks = []
for r in rows:
    if r["deck"] not in decks:
        decks.append(r["deck"])
for d in decks:
    rs = [r for r in rows if r["deck"] == d]
    hdr = [
        f"{r['cfg']}/cheb{r['cheb']}" + ("" if r["preload"] else "/nopre") for r in rs
    ]
    print(f"\n### {d}")
    print("| family | " + " | ".join(hdr) + " |")
    print("|---|" + "---:|" * len(rs))
    print(
        "| **render total** | "
        + " | ".join(f"{r['med']['render_total']:.3f}" for r in rs)
        + " |"
    )
    seen = set()
    for b, ks in B.items():
        seen.update(ks)
        vals = [sum(r["med"].get(k, 0.0) for k in ks) for r in rs]
        if max(vals) < 0.0005:
            continue
        print(f"| {b} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    other = set()
    for r in rs:
        other.update(k for k in r["med"] if k not in seen and k != "render_total")
    for k in sorted(other):
        vals = [r["med"].get(k, 0.0) for r in rs]
        if max(vals) >= 0.0005:
            print(f"| ?{k} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    print(
        "| fill minus crossing | "
        + " | ".join(
            f"{r['med']['render_total'] - r['med'].get('render_other', 0) - sum(r['med'].get(k, 0) for k in ('cross_cheb_serve', 'cross_axis_data', 'cross_block', 'cross_self')):.3f}"
            for r in rs
        )
        + " |"
    )
    print("| sectors | " + " | ".join(str(r["sectors"]) for r in rs) + " |")
    print(
        "| table boxes | "
        + " | ".join(str(r.get("cheb_counts", {}).get("boxes", "")) for r in rs)
        + " |"
    )
