"""Review the Wedge checkout without rebuilding Lean or running an optimizer."""
import argparse
import os
import subprocess
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from audit_repository import NUMERICS, OLD18, ROOT


# The saved records are UTF-8. Windows would otherwise read and print them in its own code page.
UTF8 = {**os.environ, "PYTHONUTF8": "1"}


def checks(local, numerics):
    full = "archive/full18/research/full18"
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
    if not command[0].startswith("manuscript/"):
        return subprocess.run([sys.executable, "-B", *command], cwd=ROOT, env=UTF8).returncode
    # The programs of the December 25 edition may not be edited. They look for research/full18 in the
    # folder they are started from, and one of them for paper_optics/working.
    command = [str(ROOT / part) if (ROOT / part).exists() else part for part in command]
    if not command[0].endswith("independent_snell.py"):
        return subprocess.run([sys.executable, "-B", *command], cwd=OLD18, env=UTF8).returncode
    study = "research/full18/blind_full_prior_2026_12_01"
    sources = {
        f"{study}/realistic_results_20261210.json": OLD18 / study / "realistic_results_20261210.json",
        f"{study}/realistic_known_glass_results_20261211.json":
            OLD18 / study / "realistic_known_glass_results_20261211.json",
        "paper_optics/working/data/800Hz/new120.json": ROOT / "manuscript/edition/data/800Hz/new120.json",
    }
    with TemporaryDirectory(prefix="wedge-") as temp:
        for name, source in sources.items():
            (Path(temp) / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, Path(temp) / name)
        return subprocess.run([sys.executable, "-B", *command], cwd=temp, env=UTF8).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true",
                        help="include what only the authors' folder has: the December 24 draft and the large outputs")
    parser.add_argument("--numerics", action="store_true",
                        help="also replay the five numerical checks of the December 25 edition (NumPy, SciPy, mpmath)")
    args = parser.parse_args()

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
        print("Files that are not on GitHub were skipped. Run with --local in the authors' folder to include them.")
    if not args.numerics:
        print("Numerical replays were skipped. Run with --numerics to include them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
