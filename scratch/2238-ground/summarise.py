"""momwire#2238 step 3: the README's tables from the probes' JSON lines.

    python summarise.py agree.jsonl agree_force_dense.jsonl perf.jsonl

Agreement: one row per (family, N, ground, variant, route). Timing: the
median over rounds of each (ground, variant, N, mode), with the route's
fill, factor and peak RSS beside dense's, and |dZ|/|Z| of the route's Z
against the same round's dense Z (the pairs run back to back)."""

import json
import statistics
import sys
from collections import defaultdict


def rows(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def agree(path):
    print(
        "| family | N | ground | variant | route | group | n | fill rows | dZ | dI | dY | dX |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows(path):
        if "worst_buried" in r:
            print()
            print(f"worst (force_dense={r['force_dense']}):")
            for k in ("worst_not_buried", "worst_buried"):
                if r[k]:
                    print(
                        f"- {k}: " + ", ".join(f"{a} {b:.1e}" for a, b in r[k].items())
                    )
            print()
            continue
        fam = "bs2" if r["family"] == "BSplineSolver" else "sin"
        print(
            f"| {fam} | {r['N']} | {r['ground']} | {r['variant']} | {r['route']} "
            f"| {r['group'] or '-'} | {r['n']} | {r['fill_rows']} "
            f"| {r['dz']:.1e} | {r['dI']:.1e} | {r['dY']:.1e} | {r['dX']:.1e} |"
        )


def perf(path):
    by = defaultdict(list)
    for r in rows(path):
        by[(r["ground"], r["variant"], r["N"], r["mode"])].append(r)
    med = {}
    for key, rs in by.items():
        med[key] = {
            k: statistics.median(x[k] for x in rs)
            for k in ("cold_wall_s", "wall_s", "fill_s", "factor_s", "peak_rss_mb")
        }
        med[key]["rounds"] = len(rs)
        med[key]["segments"] = rs[0]["segments"]
        med[key]["route"] = rs[0].get("route")
        dense = by.get(key[:3] + ("dense",))
        if key[3] != "dense" and dense:
            med[key]["dz"] = max(
                abs(complex(*a["z"]) - complex(*b["z"])) / abs(complex(*b["z"]))
                for a, b in zip(rs, dense)
            )
    print(
        "| ground | deck | N | segs | mode | rounds | cold s | warm s | fill s "
        "| factor s | peak RSS MB | fill rows / n | dZ vs dense |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(med, key=lambda k: (k[0], k[1], k[2], k[3] != "dense", k[3])):
        m = med[key]
        rt = m["route"] or {}
        fr = f"{rt.get('fill_rows')} / {rt.get('n')}" if rt else "-"
        dz = f"{m['dz']:.1e}" if "dz" in m else "-"
        print(
            f"| {key[0]} | {key[1]} | {key[2]} | {m['segments']} | {key[3]} "
            f"| {m['rounds']} | {m['cold_wall_s']:.2f} | {m['wall_s']:.2f} "
            f"| {m['fill_s']:.2f} | {m['factor_s']:.3f} | {m['peak_rss_mb']:.0f} "
            f"| {fr} | {dz} |"
        )


if __name__ == "__main__":
    agree_path, force_path, perf_path = sys.argv[1:4]
    print("## agree")
    agree(agree_path)
    print("## agree, MOMWIRE_CROSSING_FORCE_DENSE=1")
    agree(force_path)
    print("## perf")
    perf(perf_path)
