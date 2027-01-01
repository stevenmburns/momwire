"""The printed source impedances of a NEC-2, NEC-4.2 or NEC-5 printout."""

import re

FL = re.compile(r"[-+]?\d*\.\d+E[-+]\d\d")


def impedances(text):
    out = []
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in ln:
            for row in lines[i + 1 : i + 40]:
                f = FL.findall(row)
                if len(f) >= 8:
                    out.append([float(f[4]), float(f[5])])
                elif "---" in row and out:
                    break
    return out
