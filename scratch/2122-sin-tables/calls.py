"""Per function of an object file, the sin/cos call targets (relocations)."""

import re
import subprocess
import sys
import collections

out = subprocess.run(
    ["objdump", "-dr", "--no-show-raw-insn", sys.argv[1]],
    capture_output=True,
    text=True,
).stdout
fn = None
res = collections.defaultdict(collections.Counter)
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
    if m:
        fn = m.group(1)
        continue
    m = re.search(r"R_X86_64_PLT32\s+(\S+)", line)
    if m and fn:
        t = m.group(1).split("-")[0]
        if re.search(r"(^|_)(sin|cos|sincos)(f)?$|_ZGV.*_(sin|cos|sincos)$", t):
            res[fn][t] += 1
for f, c in res.items():
    d = subprocess.run(["c++filt", f], capture_output=True, text=True).stdout.strip()
    d = re.sub(r"\(.*\)", "(...)", d)[:110]
    print(f"{d:110s} {dict(c)}")
