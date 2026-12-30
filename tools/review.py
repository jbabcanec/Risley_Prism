"""Review the Wedge checkout without rebuilding Lean or running an optimizer."""
import argparse
import os
import subprocess
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from audit_repository import NUMERICS, ROOT


# The saved records are UTF-8. Windows would otherwise read and print them in its own code page.
UTF8 = {**os.environ, "PYTHONUTF8": "1"}


def checks(local, numerics):
    full = "research/full18"
    example = f"{full}/realizability_2026_12_22/engine"
    yield ["tools/audit_repository.py"] + (["--local"] if local else [])
    yield ["-S", "tools/prepare_scan_bundle.py", "--check"]
    yield [f"{full}/finite_2026_12_24/verify_finite.py"]
    yield [f"{full}/solve_scan.py", f"{example}/example.json", "--verify",
           f"{example}/example_receipt.json"]
    if numerics:
        for name in NUMERICS:
            file = f"manuscript/edition/checks/{name}.py"
            data = "manuscript/edition/data"
            extra = {"interval_replay": ["--data", data], "replay_vector": [data]}
            yield [file, *extra.get(name, [])]


def run_checked(command):
    if not command[0].endswith("/independent_snell.py"):
        return subprocess.run([sys.executable, "-B", *command], cwd=ROOT, env=UTF8).returncode
    # Restore the three recorded relative input names for this one immutable script.
    study = Path("research/full18/blind_full_prior_2026_12_01")
    with TemporaryDirectory(prefix="wedge-") as temp:
        base = Path(temp)
        files = [
            study / "realistic_results_20261210.json",
            study / "realistic_known_glass_results_20261211.json",
            Path("paper_optics/working/data/800Hz/new120.json"),
        ]
        for name in files:
            source = ROOT / str(name.as_posix()).replace("paper_optics/working/", "manuscript/edition/")
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, base / name)
        return subprocess.run([sys.executable, "-B", ROOT / command[0]], cwd=base, env=UTF8).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true",
                        help="include the authors' private index, paper editions and local inventory")
    parser.add_argument("--numerics", action="store_true",
                        help="also replay five private checks with NumPy, SciPy and mpmath (requires --local)")
    args = parser.parse_args()
    if args.numerics and not args.local:
        parser.error("--numerics requires --local")

    print("Checking recorded Lean evidence, fold regeneration and a saved solver receipt. "
          "No Lean rebuild or new solution search.", flush=True)
    for command in checks(args.local, args.numerics):
        label = " ".join(command)
        print(f"\n> python -B {label}", flush=True)
        code = run_checked(command)
        if code:
            print(f"Review stopped after {label} (exit {code}).", file=sys.stderr)
            return code

    print("\nPASS on all requested checks.")
    if not args.local:
        print("Private files were skipped. Run with --local in the authors' checkout to include them.")
    elif not args.numerics:
        print("Numerical replays were skipped. Run with --local --numerics to include them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
