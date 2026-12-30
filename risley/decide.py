"""Yes or no, with a receipt: can any scanner of a given class pass these spots?

This is the older decision solver of the archive in studies/. It returns a scanner that passes the
spots, or a certificate that none does, or an unresolved result when its budget runs out. It works
for prisms whose first face is square to the axis and needs only the standard library to verify a
receipt.

    python -m risley.decide examples/decision/scan.json --verify examples/decision/witness.json
"""
import sys
from pathlib import Path

_STUDIES = str(Path(__file__).resolve().parents[1] / "studies")
if _STUDIES not in sys.path:
    sys.path.insert(0, _STUDIES)                          # the archived engine imports from there

from research.full18.realizability_2026_12_22.engine import Problem, load, solve, verify  # noqa: E402

__all__ = ["Problem", "load", "solve", "verify"]

if __name__ == "__main__":
    from research.full18.realizability_2026_12_22.engine.__main__ import main
    raise SystemExit(main())
