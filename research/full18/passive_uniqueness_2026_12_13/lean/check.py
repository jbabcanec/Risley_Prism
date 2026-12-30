"""Check the December passive identification lemmas with Lean 4.33.0.

The integer certificates are untrusted proposals. Lean checks the entries
against its own formulas as well as both left-inverse identities.
Run from any directory. Only temporary files are written during replay.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from fractions import Fraction
from hashlib import sha256
from math import lcm
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import Lock

HERE = Path(__file__).resolve().parent
LOG_LOCK = Lock()
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from check_rank_bridge import matrix


def clear(row):
    d = lcm(*(z.denominator for z in row))
    return [int(d * z) for z in row], d


def left_inverse(rows):
    n = len(rows)
    a = [
        list(map(Fraction, row)) + [Fraction(i == j) for j in range(n)]
        for i, row in enumerate(rows)
    ]
    for j in range(n):
        i = next(i for i in range(j, n) if a[i][j])
        a[i], a[j] = a[j], a[i]
        a[j] = [x / a[j][j] for x in a[j]]
        for i in range(n):
            if i != j and a[i][j]:
                a[i] = [x - a[i][j] * y for x, y in zip(a[i], a[j])]
    return [r[n:] for r in a]


def lean_matrix(name, m):
    rows = ",\n     ".join(str(list(row)) for row in m)
    return (f"def {name} : Nat → Nat → Int :=\n"
            f"  let rows : List (List Int) :=\n    [{rows}]\n"
            "  fun i j => (rows.getD i []).getD j 0\n")


def lean_vector(name, v):
    return f"def {name} (i : Nat) : Int := ({list(v)} : List Int).getD i 0\n"


def instance(n):
    rows = matrix()
    if n == 18:
        rows = [r[:15] + r[22:25] for r in rows[:18]]
    elif n == 33:
        rows = rows[:33]
    else:
        raise ValueError(n)
    m, d = zip(*(clear(row) for row in rows))
    left, s = zip(*(clear(row) for row in left_inverse(m)))
    data = (lean_matrix("M", m) + lean_vector("rowScale", d)
            + lean_matrix("L", left) + lean_vector("scale", s))
    tail = """
namespace Wedge.Minor.CaseSIZE
open Lean.Grind
variable {K : Type} [Field K]
DATA

theorem rowAgreement : agree SIZE M rowScale = true := by decide +kernel

theorem certificate : (List.range SIZE).all (validRow SIZE L M scale) = true := by
  decide +kernel

theorem full_column_rank [IsCharP K 0] (x y : Nat → K)
    (e : ∀ j, j < SIZE → observe SIZE x j = observe SIZE y j) :
    ∀ i, i < SIZE → x i = y i :=
  witness SIZE L M rowScale scale rowAgreement certificate x y e

#print axioms rowAgreement
#print axioms certificate
#print axioms full_column_rank
end Wedge.Minor.CaseSIZE
"""
    return ((HERE / "RankCertificate.lean").read_text(encoding="utf-8")
            + tail.replace("SIZE", str(n)).replace("DATA", data))


def check(command, path, scratch, *, emit=False, extra=()):
    """Check in an isolated directory, rejecting undeclared proof dependencies."""
    source = path.read_bytes()
    if re.search(rb"\b(sorry|admit|native_decide|axiom|unsafe)\b", source):
        raise RuntimeError(f"Forbidden proof escape in {path.name}")
    digest = sha256(source).hexdigest()
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, (scratch, *extra))))
    cmd = command + ["-j2", "-M", "3700", "-R", str(path.parent)]
    if emit:
        cmd.extend(["-o", str(scratch / (path.stem + ".olean"))])
    result = subprocess.run(cmd + [str(path)], env=env, capture_output=True, encoding="utf-8")
    text = result.stdout + result.stderr
    with LOG_LOCK:
        print(path.name, digest)
        print(text, end="", flush=True)
    if path.read_bytes() != source:
        raise RuntimeError(f"Source changed while checking {path.name}")
    result.check_returncode()
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    checks = re.findall(r"depends on axioms:\s*\[([^\]]*)\]", text)
    reports = len(checks) + text.count("does not depend on any axioms")
    if reports == 0 or reports != source.count(b"#print axioms ") or "warning:" in text or "sorryAx" in text:
        raise RuntimeError(f"Incomplete axiom report or unexpected diagnostics in {path.name}")
    for axioms in checks:
        if set(axioms.split(", ")) - allowed:
            raise RuntimeError(f"Unexpected axioms {axioms}")
    if path.stem.startswith("Case") and ".full_column_rank'" not in text:
        raise RuntimeError("Missing final injectivity theorem")
    if path.stem == "Ranks" and text.count(".full_column_rank'") != 2:
        raise RuntimeError("Missing one of the two final injectivity theorems")
    return reports


BRIDGES = ("PhaseBridge", "SnellJet", "OpticalBridge", "RadicalTower",
           "SpatialRecovery", "AngularStages", "TerminalQuadratic", "RotorAlignment",
           "OrderedOptics", "EulerExponents", "EulerHarmonics", "PhysicalReadout")
# Each group can start once all imports in the previous groups are built.
# Module order within a group is topological. Imports determine parallelism.
ANALYSIS = (
    ("GermJet", "AnalyticStage", "RotorRadical", "RankPersistence",
     "GermRay", "FiniteChart", "GlassLevels", "RotorField", "GermQuadratic",
     "ScaledColumn", "RealStages", "WitnessClock", "SplitLevels", "RotorChart",
     "GermInverse", "ScannerLimit", "WedgeOrbit", "RotorCubic", "ColumnRates",
     "NativeRank", "RealFractions", "Identification", "WitnessValues",
     "Descent", "RealReadout", "SliceAlgebra", "WitnessRank"),
    ("NativePath", "WitnessDirections", "CentralPath", "WitnessFactors",
     "SmoothPath", "PathVelocity", "WitnessBlocks", "InteriorPath", "NativeJacobian"),
    ("NativePersistence", "WitnessTheorem"),
)


def check_group(names, command, scratch, extra, jobs):
    """Build modules in the fresh scratch directory, after their local imports."""
    def verify(path, dependencies):
        for dep in dependencies:
            dep.result()
        return check(command, path, scratch, emit=True, extra=extra)

    tasks = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name in names:
            path = HERE / (name + ".lean")
            imports = re.findall(r"^import (\w+)", path.read_text(encoding="utf-8"), re.M)
            dependencies = [tasks[module] for module in imports if module in names]
            tasks[name] = pool.submit(verify, path, dependencies)
        return sum(f.result() for f in tasks.values())


def library_paths(root):
    """Search a prebuilt Lake project or a temporary unpack of the pinned cache."""
    root = root.resolve()
    lake = root / ".lake"
    paths = [lake / "build/lib/lean"]
    paths.extend(p / ".lake/build/lib/lean" for p in sorted((lake / "packages").iterdir()) if p.is_dir())
    if not any((p / "Mathlib.olean").is_file() for p in paths):
        raise RuntimeError("No Mathlib.olean found in the supplied build directory")
    return paths


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lean", help="direct path to lean 4.33.0 instead of elan")
    cli.add_argument("--jobs", type=int, default=1, choices=range(1, 5),
                     help="number of concurrent Lean processes, default 1")
    opt = cli.add_mutually_exclusive_group()
    opt.add_argument("--only", choices=["bridges", "18", "33"])
    opt.add_argument("--mathlib-root", type=Path,
                     help="include all Mathlib proofs using this external Lake build")
    args = cli.parse_args()
    command = [args.lean] if args.lean else ["lean", "+leanprover/lean4:v4.33.0"]
    version = subprocess.check_output(command + ["--version"], encoding="utf-8").strip()
    if "version 4.33.0," not in version:
        raise RuntimeError(version)
    print(version, flush=True)
    extra = library_paths(args.mathlib_root) if args.mathlib_root else []
    total = 0
    with tempfile.TemporaryDirectory(prefix="WedgeRank-") as work:
        scratch = Path(work)
        if args.only in ("18", "33"):
            path = scratch / f"Case{args.only}.lean"
            path.write_bytes(instance(int(args.only)).encode("utf-8"))
            total += check(command, path, scratch)
        else:
            if args.only != "bridges":
                path = scratch / "Ranks.lean"
                small = instance(18)
                code = instance(33) + small[small.index("namespace Wedge.Minor.Case18"):]
                path.write_bytes(code.encode("utf-8"))
                total += check(command, path, scratch, emit=True)
            total += check_group(BRIDGES, command, scratch, (), args.jobs)
            for group in ANALYSIS if extra else ():
                total += check_group(group, command, scratch, extra, args.jobs)
    suffix = "including Mathlib modules" if extra else "without Mathlib modules"
    print(f"Checked {total} axiom reports {suffix}.")


if __name__ == "__main__":
    main()
