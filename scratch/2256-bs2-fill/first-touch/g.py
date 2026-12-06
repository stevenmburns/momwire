"""exe_gate.py with the switch MOMWIRE_X_PAIR_REUSE (mode on = 1) in place of
the cross-triple one (momwire#2256 item 4).

usage: g.py ROOT run|py|cmp ARGS...   (exe_gate.py's ARGS, ROOT its tree)
"""

import importlib
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    sys.path.insert(0, str(root / "scratch" / "2237-triple-memo"))
    exe_gate = importlib.import_module("exe_gate")
    exe_gate.ROOT = root
    exe_gate.ENV = "MOMWIRE_X_PAIR_REUSE"
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    exe_gate.main()


if __name__ == "__main__":
    main()
