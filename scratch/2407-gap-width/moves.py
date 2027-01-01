# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Moves per route: today -> feed_break, today -> feed_gap, feed_break -> feed_gap."""

import json
import glob
import sys
import numpy as np


def load(d, a):
    return {r["deck"]: r for r in map(json.loads, open(f"corpus_{d}_{a}.jsonl"))}


def worst(p, q):
    v = [
        abs(complex(*x) - complex(*y)) / abs(complex(*x))
        for x, y in zip(p, q)
        if complex(*x)
    ]
    return 100 * max(v) if v and len(p) == len(q) else None


def stat(n, rows):
    v = np.array([x for _, x in rows])
    mv = v[v > 1e-3]
    print(
        f"{n:28s} decks {len(v)} moved {len(mv)}"
        + (
            f"  median {np.median(mv):.2f} p90 {np.percentile(mv, 90):.1f} worst {max(mv):.0f} %  top: "
            + ", ".join(
                f"{k.split('/')[-1]} {x:.0f}"
                for k, x in sorted(rows, key=lambda r: -r[1])[:6]
            )
            if len(mv)
            else ""
        )
    )


if __name__ != "__main__":
    raise_ = None
for d in ("nec2", "nec42", "nec5") if __name__ == "__main__" else ():
    T, B, G = load(d, "today"), load(d, "break"), load(d, "gap")
    ref = sum("refused" in r for r in G.values()) - sum(
        "refused" in r for r in T.values()
    )
    un = [
        k
        for k, r in G.items()
        if r["z"]
        and any(
            len([p for p in s.get("ports", [])]) > s.get("corrected", 0)
            for s in r["ran"]
        )
    ]
    ports = sum(len(s.get("ports", [])) for r in G.values() for s in r["ran"])
    cor = sum(s.get("corrected", 0) for r in G.values() for s in r["ran"])
    print(
        d,
        "new refusals",
        ref,
        "ports",
        ports,
        "corrected",
        cor,
        "decks with an uncorrected port",
        len(un),
        [u.split("/")[-1] for u in un[:8]],
    )
    for n, A, C in (
        ("today -> break", T, B),
        ("today -> gap", T, G),
        ("break -> gap", B, G),
    ):
        rows = [(k, worst(A[k]["z"], C[k]["z"])) for k in A if k in C and A[k]["z"]]
        rows = [r for r in rows if r[1] is not None]
        stat(f"{d} {n}", rows)
        if n == "today -> gap":
            open(f"top_{d}.txt", "w").write(
                "\n".join(k for k, x in sorted(rows, key=lambda r: -r[1])[:40])
            )
