"""Loader. finder.py imports this checker for 18 unknowns, and the blind search for 24 does not use it.

The checker and the programs it needs are in archive/full18.
"""
import importlib.util
from pathlib import Path
import sys

_old = Path(__file__).resolve().parents[3] / "archive" / "full18"
_home = _old / "research" / "full18" / "feasibility_2026_11_18"
sys.path += [str(_old), str(_home)]                       # for risley_lattice and impossibility_checks
_spec = importlib.util.spec_from_file_location("witness", _home / "witness.py")
sys.modules["witness"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sys.modules["witness"])
