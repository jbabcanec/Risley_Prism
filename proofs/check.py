"""Check the timed proof chain or forward Lean rebuild options to the pinned verifier."""
import os
from pathlib import Path
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[1] / "studies"
VERIFY = WORKSPACE / "research/full18/finite_2026_12_24/verify_finite.py"

if __name__ == "__main__":
    os.environ["PYTHONUTF8"] = "1"                        # the archived scripts print mathematical symbols
    raise SystemExit(subprocess.call([sys.executable, "-B", str(VERIFY), *sys.argv[1:]],
                                    cwd=WORKSPACE))
