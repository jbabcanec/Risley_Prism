"""Replay the exact optical example, angular inequalities and two Lean modules.

Run from the Wedge root with Python 3.11 or later. Add --mathlib-root
PATH for a local Lean 4.33.0 Mathlib build, or --optics-only to omit Lean.
No network, solver search or changes to the existing nine-module replay.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import verify_compression as replay
import verify_nonvanishing


def check_optics():
    from research.full18.geometric_inverse_2026_12_22 import rank_two, rank_three
    from research.full18.practical_2026_11_18 import timed_trace

    verify_nonvanishing.constants()
    print("PASS  rational bounds for the three angular columns")
    rank_two.check()
    rank_three.check()
    print("PASS  interval rank for all three pairs and the full torus")
    chart = dict.fromkeys(timed_trace.NATIVE, Q(0))
    chart.update(n1=Q(3, 2), n2=Q(3, 2), n3=Q(3, 2),
                 r3=Q(64, 261), g=Q(6), d=Q(255, 2))
    # The older trace() wrapper uses a local start chart. Stay in it.
    for t in map(Q, ("0", "1/8", "-1/8", "1/11", "-2/15")):
        chart["p3"] = t
        expected = (16*(1-t*t)/(1+t*t), 32*t/(1+t*t))
        result = timed_trace.trace((Q(0),), chart, 192)
        if result is None:
            raise ArithmeticError(f"Prior or ray guards failed at {t}")
        hits, guards = result
        if not guards or min(map(Q, guards.values())) <= 0:
            raise ArithmeticError(f"Zero guard at {t}")
        for interval, target in zip(hits[0], expected, strict=True):
            if not interval.lower <= target <= interval.upper:
                raise ArithmeticError(f"Snell coordinate mismatch at {t}")
            if interval.upper - interval.lower > Q(1, 10**45):
                raise ArithmeticError("Wide interval")
    print("PASS  five exact rational rotors in the original 192-bit outward tracer")
    print("      all guards positive, coordinate widths at most 1e-45 mm")
    for file in (Path(__file__), Path(verify_nonvanishing.__file__),
                 Path(rank_two.__file__), Path(rank_three.__file__), Path(timed_trace.__file__)):
        print(file.name, "SHA256", hashlib.sha256(file.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mathlib-root", type=Path)
    parser.add_argument("--optics-only", action="store_true")
    args = parser.parse_args()
    check_optics()
    if args.optics_only:
        return
    tools = replay.tool_dir()
    lean = shutil.which("lean", path=str(tools))
    if not lean:
        raise RuntimeError("Pinned Lean executable unavailable")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    if "version 4.33.0," not in version:
        raise RuntimeError(version)
    print(version, flush=True)
    targets = {
        "SharpExamples.lean": replay.TARGETS["SharpExamples.lean"],
        "SnellSharp.lean": {"axial_snell", "slot_restriction", "slot_isometry",
                            "slot_no_return", "slot_distance", "slot_lip", "slot_minimum",
                            "slot_ratio", "slot_near", "slot_fixed"},
    }
    with tempfile.TemporaryDirectory(prefix="WedgeSnell-") as work:
        scratch = Path(work)
        with replay.mathlib(args.mathlib_root, scratch, tools) as path:
            env = dict(os.environ, LEAN_PATH=str(scratch)+os.pathsep+path)
            count = sum(replay.check(lean, HERE/name, required, scratch, env)
                        for name, required in targets.items())
            if any((scratch/name).read_bytes() != (HERE/name).read_bytes() for name in targets):
                raise RuntimeError("Source changed during replay")
    print(f"PASS  {count} axiom reports across 2 modules, including 10 in SnellSharp.lean")


if __name__ == "__main__":
    main()
