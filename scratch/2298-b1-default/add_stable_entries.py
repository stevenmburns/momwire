"""momwire#2298: write the stable-path goldens of the B1 deck alone and append
their manifest entries, leaving every other golden, entry and the corpus's
commit and regime as they are (`--corpus stable` would rewrite all 90 on this
machine, whose stack is not the one the manifest records).

Each new entry carries `written`: the commit and CPU that printed it. Run
`golden_printouts.py --corpus stable --check` before (0 of 90 moved on this
machine) and after.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "golden_printouts", ROOT / "scripts" / "golden_printouts.py"
)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

if os.environ.get("MOMWIRE_SOMM_CACHE") != "0":
    sys.exit("run with MOMWIRE_SOMM_CACHE=0, the corpus regime")
if any(k.startswith("MOMWIRE_X_") for k in os.environ):
    sys.exit("unset every MOMWIRE_X_ variable: the corpus is the default path")
dirty = subprocess.run(
    ["git", "status", "--porcelain", "--", "src"],
    cwd=ROOT,
    capture_output=True,
    text=True,
    check=True,
).stdout
if dirty:
    sys.exit("src/ has uncommitted changes:\n" + dirty)
commit = subprocess.run(
    ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
).stdout.strip()
cpu = G.regime()["cpu"]

manifest = json.loads(G.STABLE_MANIFEST.read_text())
have = {(e["deck"], e["dialect"], e["basis"]) for e in manifest["entries"]}
new = [c for c in G.STABLE_CASES if c not in have]
assert new == list(G.STABLE_CASES[len(manifest["entries"]) :]), new
for deck, dialect, basis in new:
    text = G.render_stable(deck, dialect, basis)
    path = G.stable_golden_path(deck, dialect, basis)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("latin-1"))
    manifest["entries"].append(
        {
            "deck": deck,
            "dialect": dialect,
            "basis": basis,
            "golden": path.relative_to(G.STABLE).as_posix(),
            "deck_sha256": G._sha((G.FIXTURES / deck).read_bytes()),
            "printout_sha256": G._sha(text.encode("latin-1")),
            "written": {"commit": commit, "cpu": cpu},
        }
    )
    print(f"wrote {path.relative_to(ROOT)}")
G.STABLE_MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
