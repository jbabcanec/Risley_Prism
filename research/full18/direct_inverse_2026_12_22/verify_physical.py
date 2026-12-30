"""Clean Lean replay for the physical Snell subtheorems. See PhysicalStatus.md for scope."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import verify_compression as v

BASE = ("Compression", "SingularCompression", "LineAnalytic")
PHYSICAL = {
    "SnellLaw": {"snell_prior", "active_kick", "active_coordinates"},
    "SnellAnalytic": {"snell_analytic", "physical_thin_of_active_line"},
    "Pairing": {"snell_positive_pairing", "snell_column_nonzero", "snell_position_table"},
    "Resonance": {"resonance_axial_exclusion", "resonance_locked_axial", "resonance_tilt_polynomial"},
    "GlassBounds": {"physical_signed_lengths"},
    "AngleDegree": {"follows_step", "angular_separation"},
    "PhasePlanes": {"snell_transverse", "physical_two_angle_chart"},
    "FreePole": {"last_poles_exist", "last_pair_impossible", "last_pole_transfer", "last_polynomial_constant"},
    "Transmission": {"snell_gain_direct", "snell_angular_floor"},
    "SnellBridge": {"cv_signed_transfer", "cv_source_bounds"},
    "PhysicalPairing": {"physical_pairing"},
    "Columns": {"snell_frechet_columns", "follows_column"},
    "MomentumAngles": {"momentum_angles", "momentum_continuous"},
    "PhysicalRank": {"physical_columns", "physical_nonvanishing", "physical_transverse_chart"},
    "StripRank": {"snell_strip_interior"},
    "TiltStrip": {"transverse_strip_interior"},
    "PhysicalStrip": {"physical_strip_rank", "physical_strip_thin", "physical_phase_iff",
                      "physical_phase_two_active"},
    "Launch": {"december_hardware_angles", "source_bounds"},
    "FieldLimit": {"field_below_45", "field_excludes_72"},
    "CommonRotation": {"remaining_obstruction", "phase_iff_of_common_rotation"},
    "SnellDerivative": {"snell_screen_columns", "snell_trace_derivative"},
}
STAGES = [
    [(*BASE, "AngleDegree"), ("SnellLaw", "SnellAnalytic", "SnellDerivative"),
     ("Pairing", "Resonance", "FreePole")],
    [("GlassBounds",), ("PhasePlanes",)],
    [("SnellBridge",), ("Transmission", "Columns"), ("MomentumAngles",)],
    [("PhysicalPairing", "PhysicalRank"), ("StripRank",), ("TiltStrip",)],
    [("PhysicalStrip", "CommonRotation"), ("Launch", "FieldLimit")],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mathlib-root", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    tools = v.tool_dir()
    lean = shutil.which("lean", path=str(tools))
    if not lean:
        raise RuntimeError("Missing Lean")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    if "version 4.33.0," not in version:
        raise RuntimeError(version)
    print(version, flush=True)
    with tempfile.TemporaryDirectory(prefix="WedgePhysical-") as work:
        scratch = Path(work)
        with v.mathlib(args.mathlib_root, scratch, tools) as path:
            env = dict(os.environ, LEAN_PATH=str(scratch) + os.pathsep + path)
            def run(chain):
                results = {}
                for module in chain:
                    name = module + ".lean"
                    required = v.TARGETS[name] if module in BASE else PHYSICAL[module]
                    results[module] = v.check(lean, v.HERE / name, required, scratch, env)
                return results
            all_counts = {}
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                for stage in STAGES:
                    for checks in pool.map(run, stage):
                        all_counts.update(checks)
            if all_counts.keys() != set(BASE) | set(PHYSICAL):
                raise RuntimeError("Incomplete verification")
            for module in all_counts:
                name = module + ".lean"
                if (scratch / name).read_bytes() != (v.HERE / name).read_bytes():
                    raise RuntimeError(f"Input changed during replay: {name}")
    print(f"PASS  {sum(all_counts[m] for m in PHYSICAL)} physical and supporting theorem reports"
          f" plus {sum(all_counts[m] for m in BASE)} dependency reports")
    print("Scope: subtheorems only. The full physical converse is not a verified target.")


if __name__ == "__main__":
    main()
