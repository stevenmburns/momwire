import re
import sys


def parse(path):
    txt = open(path).read()

    def table(title):
        i = txt.find(title)
        if i < 0:
            return []
        rows = []
        for line in txt[i:].splitlines()[4:]:
            if not line.strip():
                if rows:
                    break
                continue
            p = line.split()
            if not re.match(r"^\d+$", p[0]):
                break
            rows.append((int(p[0]), int(p[1]), float(p[-1])))
        return rows

    conn = table("STRUCTURE EXCITATION DATA AT NETWORK")
    src = table("ANTENNA INPUT PARAMETERS")

    def val(lbl):
        m = re.search(lbl + r"\s*=\s*([-0-9.E+]+)", txt)
        return float(m.group(1)) if m else None

    return (
        conn,
        src,
        {
            k: val(k)
            for k in [
                "INPUT POWER",
                "RADIATED POWER",
                "WIRE LOSS",
                "NETWORK LOSS",
                "EFFICIENCY",
            ]
        },
    )


if __name__ == "__main__":
    for path in sorted(sys.argv[1:]):
        conn, src, b = parse(path)
        pts = {(t, s) for t, s, _ in conn}
        pin = b["INPUT POWER"]
        sc = sum(p for *_, p in conn)
        s_off = sum(p for t, s, p in src if (t, s) not in pts)
        s_on = sum(p for t, s, p in src if (t, s) in pts)
        nl = b["NETWORK LOSS"]
        print(
            f"{path[:-4]:32s} Pin={pin:.4e} Rad={b['RADIATED POWER']:.4e} WL={b['WIRE LOSS']:.4e} NL={nl if nl is None else f'{nl:.4e}'} | -Sc={-sc:.4e} Pin-Sc={pin - sc:.4e} Pin-Sc-Soff={pin - sc - s_off:.4e} Son={s_on:.4e} Soff={s_off:.4e} conn_pts={len(pts)} src_on={sum((t, s) in pts for t, s, _ in src)}/{len(src)}"
        )
