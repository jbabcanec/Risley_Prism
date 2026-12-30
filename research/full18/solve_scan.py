"""Use 'geometry input.json' for variable dimensions, or the saved receipt CLI."""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    if sys.argv[1:2] == ["geometry"]:
        del sys.argv[1]
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            os.environ[key] = "1"
        from research.full18.geometry_2026_12_25.inverse import main
    else:
        from research.full18.realizability_2026_12_22.engine.__main__ import main

    raise SystemExit(main())
