"""Bucket families.py output into families (momwire#2318). Usage: summ.py JSONL"""

import json
import sys

B = {
    "direct+image": lambda k: k.startswith("direct+image"),
    "above remainder base (field_galerkin)": lambda k: k == "field_galerkin proj",
    "above remainder raised pairs (B1 rule/entries/corr)": lambda k: k.startswith(
        "B1 "
    ),
    "above grid (somm/census)": lambda k: (
        k in ("crossing_above_grid", "lazy_above_grid", "somm_grid (above table)")
    ),
    "below/below remainder (field_galerkin)": lambda k: k == "field_galerkin proj_bb",
    "below pair correction": lambda k: k == "below pair correction",
    "below grid": lambda k: k == "get_grid_below",
    "plan_buried": lambda k: k == "plan_buried",
    "crossing main sandwich": lambda k: (
        k in ("crossing cross blocks", "crossing main_split (above, unshared)")
    ),
    "crossing ends+corner": lambda k: (
        k
        in (
            "crossing ends+corner",
            "crossing fold_pair",
            "crossing two-radius blocks (rest)",
        )
    ),
    "crossing self completions": lambda k: (
        k
        in (
            "crossing self completions (two-radius)",
            "crossing self completions",
            "crossing self bnd+corner",
        )
    ),
    "crossing axis_data/context": lambda k: (
        k in ("crossing axis_data", "crossing_context", "crossing warn_coarse_node")
    ),
    "loading": lambda k: k == "loading",
    "routing glue (Z alloc, slices)": lambda k: k == "buried routing (rest)",
    "fill other (above-ground fill etc.)": lambda k: k == "fill (total)",
    "solve outside fill": lambda k: k == "solve (total)",
}


def cr(r):
    """The crossing serve's share of one run: every crossing family."""
    return sum(v for b, v in r["agg"].items() if b.startswith("crossing"))


rows = [json.loads(l) for l in open(sys.argv[1])]
for r in rows:
    agg = {b: 0.0 for b in B}
    for k, v in r["exc"].items():
        for b, f in B.items():
            if f(k):
                agg[b] += v
                break
        else:
            agg.setdefault("?" + k, 0.0)
            agg["?" + k] += v
    r["agg"] = agg
decks = sorted(
    {r["deck"] for r in rows}, key=lambda d: [x["deck"] for x in rows].index(d)
)
for d in decks:
    rs = [r for r in rows if r["deck"] == d]
    print(f"\n## {d}")
    print("| family | " + " | ".join(r["cfg"] for r in rs) + " |")
    print("|---|" + "---|" * len(rs))
    print("| wall | " + " | ".join(f"{r['wall']:.3f}" for r in rs) + " |")
    print("| fill_s | " + " | ".join(f"{r['fill_s']:.3f}" for r in rs) + " |")
    for b in rs[0]["agg"]:
        vals = [r["agg"].get(b, 0.0) for r in rs]
        if max(vals) < 0.001:
            continue
        print(f"| {b} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    print("| = crossing serve (all) | " + " | ".join(f"{cr(r):.3f}" for r in rs) + " |")
    print(
        "| = fill minus crossing | "
        + " | ".join(f"{r['fill_s'] - cr(r):.3f}" for r in rs)
        + " |"
    )
    print(
        "| sector | "
        + " | ".join(
            str((r["sector"] or {}).get("n_sectors"))
            + "/"
            + str((r["sector"] or {}).get("group"))
            for r in rs
        )
        + " |"
    )
