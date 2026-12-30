"""Run the coupled inverse from any directory. Use --help for input options."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from research.full18.realizability_2026_12_22.engine.__main__ import main

    raise SystemExit(main())
