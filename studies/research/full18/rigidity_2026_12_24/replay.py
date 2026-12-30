"""Audit the archived timed proofs. With --mathlib-root, rebuild in a new directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from graphlib import TopologicalSorter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "global_verification_2026_12_24"
sys.path.insert(0, str(PRIOR))
import verify as previous
from verify import digest, require, native


def local_order():
    paths = {p.stem: p for p in sorted(HERE.glob("*.lean"))}
    deps = {}
    for name, path in paths.items():
        imports = re.findall(r"^import (\w+)", path.read_text(encoding="utf-8"), re.M)
        deps[name] = sorted(set(imports).intersection(paths))
    return [(paths[name], deps[name]) for name in TopologicalSorter(deps).static_order()]


def audit():
    base = previous.audit()
    meta = json.loads((HERE / "verification.json").read_text(encoding="utf-8"))
    for key in ["lean", "mathlib"]:
        require(meta[key] == base[key], key)
    for name, expected in meta["sha256"].items():
        require(digest(previous.ROOT / name) == expected, name)
    new = {p.name: p.read_bytes() for p, _ in local_order()}
    require(len(new) == meta["modules"], "module inventory")
    require(not set(new).intersection(p.name for p, _ in previous.extension_order()), "duplicate module")
    previous.check_reports(HERE / "Proofs.log", new, meta["reports"], meta["lean"])
    proposed = subprocess.check_output([sys.executable, "-B", str(HERE / "fold_data.py")])
    require(proposed.replace(b"\r\n", b"\n") == new["FoldData.lean"].replace(b"\r\n", b"\n"),
            "fold certificate regeneration")
    print(f"Rigidity and sampling: {len(new)} files, {meta['reports']} standard axiom reports.")
    print("PASS source and log audit, including exact fold certificate regeneration.")
    print("Alignment and the normalized physical fold remain hypotheses.")
    return base, meta


def build_group(order, command, scratch, extra, jobs):
    def build(path, before):
        for task in before:
            task.result()
        return native.check(command, path, scratch, emit=True, extra=extra)

    tasks = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for path, deps in order:
            tasks[path.stem] = pool.submit(build, path, [tasks[k] for k in deps])
        return sum(task.result() for task in tasks.values())


def joint_source():
    lines = (HERE / "Proofs.log").read_text(encoding="utf-8").splitlines()
    imports = [m[1][:-5] for line in lines if (m := previous.HEADER.fullmatch(line))]
    names = [m[1] for line in lines if (m := previous.REPORT.fullmatch(line))]
    body = ["import " + name for name in imports] + ["#print axioms " + name for name in names]
    return ("\n".join(body) + "\n").encode()


def replay(args, base, meta):
    cmd = [args.lean] if args.lean else ["lean", "+leanprover/lean4:v4.33.0"]
    version = subprocess.check_output(cmd + ["--version"], encoding="utf-8").strip()
    print(version, flush=True)
    require("version 4.33.0," in version, version)
    extra = native.library_paths(args.mathlib_root)
    with tempfile.TemporaryDirectory(prefix="WedgeRigidity-") as tmp:
        scratch = Path(tmp)
        ranks = scratch / "Ranks.lean"
        ranks.write_bytes(previous.rank_source())
        total = native.check(cmd, ranks, scratch, emit=True)
        total += native.check_group(native.BRIDGES, cmd, scratch, (), args.jobs)
        for group in native.ANALYSIS:
            total += native.check_group(group, cmd, scratch, extra, args.jobs)
        require(total == base["Native"]["reports"], "base report count")
        ext = build_group(previous.extension_order(), cmd, scratch, extra, args.jobs)
        require(ext == base["Extensions"]["reports"], "extension report count")
        new = build_group(local_order(), cmd, scratch, extra, args.jobs)
        require(new == meta["reports"], "new report count")
        joint = scratch / "JointChecks.lean"
        joint.write_bytes(joint_source())
        require(native.check(cmd, joint, scratch, extra=extra) == new, "joint import")
        print(f"PASS fresh Lean build of timed results, {total + ext + new} axiom reports.")
        print("The separate drawing project was audited from its saved logs only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mathlib-root", type=Path, help="recompile against a pinned prebuilt Mathlib")
    parser.add_argument("--lean", help="path to the Lean 4.33.0 executable")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    base, meta = audit()
    if args.mathlib_root:
        replay(args, base, meta)
    else:
        print("Audit only. Pass --mathlib-root to invoke Lean.")


if __name__ == "__main__":
    main()
