# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Write table.log (make_table.py's stderr) into src/momwire/_feed_gap.py."""

import re
import sys
import textwrap

rows = [
    list(map(float, l[1:].split()))[1:] for l in open(sys.argv[1]) if l.startswith("# ")
]
p = "../../src/momwire/_feed_gap.py"
s = open(p).read()
t = "# fmt: off\n"
for n, c in zip(("_CENTRE", "_KNOT", "_IMAGE"), zip(*rows)):
    c = c[:25] if n == "_IMAGE" else c  # to h/a 56: flat past it (_IMAGE_MAX)
    t += (
        f"{n} = (\n"
        + textwrap.fill(
            ", ".join(f"{v:.4f}" for v in c) + ",",
            84,
            initial_indent="    ",
            subsequent_indent="    ",
        )
        + "\n)\n"
    )
t += "# fmt: on"
s = (
    s.replace("#TABLES#", t)
    if "#TABLES#" in s
    else re.sub(r"# fmt: off\n.*?# fmt: on", lambda m: t, s, flags=re.S)
)
open(p, "w").write(s)
