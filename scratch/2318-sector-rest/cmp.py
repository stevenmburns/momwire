"""Before / after per family (momwire#2318). Usage: cmp.py BASE.jsonl AFTER.jsonl"""

import json
import sys

F = {
    "total": ["render_total"],
    "plan_buried": [
        "plan_buried",
        "plan.serve_plan",
        "plan.below_pairs",
        "plan.same_wire",
        "plan.raised_nodes",
        "plan.nodes",
        "plan.remainder_nodes",
        "plan.crossing_junctions",
        "plan.refuse",
        "plan.grazing_probe",
    ],
    "B1 rule": ["b1_rule"],
    "B1 rest": [
        "somm_grid",
        "above_grid",
        "fg_proj",
        "b1_pair_entries",
        "b1_pair_correction",
        "b1_remainder",
    ],
    "dir+img": ["dir_below", "dir_above", "img_above", "img_below"],
    "below rem+corr": ["grid_below", "fg_proj_bb", "below_pair_correction"],
    "cross table": ["cross_cheb_serve"],
    "cross py": ["cross_axis_data", "cross_block", "cross_self"],
    "solve": ["render_other"],
}


def load(p):
    out = {}
    for line in open(p):
        d = json.loads(line)
        if d["preload"]:
            out[(d["deck"], d["cfg"], d["cheb"])] = d
    return out


b, a = load(sys.argv[1]), load(sys.argv[2])
cols = list(F)
print("| deck | cfg | cheb | " + " | ".join(cols) + " |")
print("|---|---|---|" + "---:|" * len(cols))
for k in b:
    if k not in a:
        continue
    cells = []
    for f in cols:
        vb = sum(b[k]["med"].get(x, 0.0) for x in F[f])
        va = sum(a[k]["med"].get(x, 0.0) for x in F[f])
        cells.append(f"{vb:.3f} → {va:.3f}")
    print(f"| {k[0][:-4]} | {k[1]} | {k[2]} | " + " | ".join(cells) + " |")
