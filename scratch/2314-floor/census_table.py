"""momwire#2314 census summary: read the `c<pid>.jsonl` records
`census_hook.py` writes (one per multi-node crossing check any process made)
and print how many checks ran, per lane, and every check whose verdict
differs between the old floor (closest pair < 0.02 m) and the new one (some
pair < max(0.02 m, 10 a)).

    python census_table.py DIR [DIR ...]     # one DIR per lane
"""

import json
import sys
from collections import Counter
from pathlib import Path


def records(d):
    for p in sorted(Path(d).glob("c*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def where(r):
    return r["test"].rsplit(" (", 1)[0] or r["argv"]


def main(dirs):
    flips = []
    total = Counter()
    for d in dirs:
        lane = Path(d).name
        recs = list(records(d))
        verdicts = Counter((r["old_refuse"], r["new_refuse"]) for r in recs)
        total.update(verdicts)
        print(
            f"{lane}: {len(recs)} checks, {len({where(r) for r in recs})} sites; "
            f"served->served {verdicts[(False, False)]}, "
            f"refused->refused {verdicts[(True, True)]}, "
            f"served->refused {verdicts[(False, True)]}, "
            f"refused->served {verdicts[(True, False)]}"
        )
        flips += [(lane, r) for r in recs if r["old_refuse"] != r["new_refuse"]]
    print(f"all lanes: {sum(total.values())} checks, {dict(total)}")
    sites = Counter()
    for lane, r in flips:
        sites[
            (
                lane,
                where(r),
                "served->refused" if r["new_refuse"] else "refused->served",
                r["bind_a"],
                round(r["bind_sep"], 9),
            )
        ] += 1
    print(f"flips: {len(flips)} checks at {len(sites)} sites")
    for (lane, site, kind, a, sep), n in sorted(sites.items()):
        print(f"  {lane}  {kind}  a={a:g} sep={sep:g}  x{n}  {site}")


if __name__ == "__main__":
    main(sys.argv[1:])
