"""NEC-5 (licensed, black box; laptop only) on every deck in `specs.all_decks`.

python nec5_table.py OUT.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import engines
import specs

exe = Path.home() / "antennas/NEC5-downloads/nec5-linux/nec5cl"
meta = dict(
    nec5_sha256=hashlib.sha256(exe.read_bytes()).hexdigest() if exe.exists() else None
)
rows = {}
prefix = sys.argv[2] if len(sys.argv) > 2 else ""
for name, text in specs.all_decks().items():
    if not name.startswith(prefix):
        continue
    z = engines.z_nec5(text)
    rows[name] = dict(sha=specs.sha(text), z=repr(z))
    print(f"{name:<36s} NEC-5 {z.real:10.4f} {z.imag:+10.4f}j", flush=True)
Path(sys.argv[1]).write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
