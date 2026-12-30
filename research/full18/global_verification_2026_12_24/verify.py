"""Verify the recorded inputs and diagnostics, or replay Lean in a fresh directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from graphlib import TopologicalSorter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = HERE.parent / "passive_uniqueness_2026_12_13" / "lean"
PANELS = HERE.parent / "end_to_end_2026_12_23"
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE))
import check as native

sys.path.insert(0, str(PANELS))
import rebuild as panels

STD = {"propext", "Classical.choice", "Quot.sound"}
HEADER = re.compile(r"(\w+\.lean) ([a-f0-9]{64})")
REPORT = re.compile(r"'(.+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)")
PANEL = re.compile(r"(?:[\d.]+ )?(\w+\.lean)\s+(\d+) checks\s+SHA256 ([a-f0-9]{64})")
ESCAPE = re.compile(rb"\b(sorry|admit|native_decide|axiom|unsafe)\b")


def require(value, hint):
    if not value:
        raise ValueError(hint)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def rank_source():
    small = native.instance(18)
    return (native.instance(33) + small[small.index("namespace Wedge.Minor.Case18"):]).encode()


def extension_order():
    paths = {p.stem: p for p in sorted(HERE.glob("*.lean"))}
    graph = {}
    for name, p in paths.items():
        imports = set(re.findall(r"^import (\w+)", p.read_text(encoding="utf-8"), re.M))
        graph[name] = imports.intersection(paths)
    order = TopologicalSorter(graph).static_order()
    return [(paths[name], sorted(graph[name])) for name in order]


def check_reports(log, expected, count, version):
    lines = log.read_text(encoding="utf-8").splitlines()
    require(lines[0] == version and lines[-1].startswith(f"Checked {count} axiom reports"), log)
    seen, reports = {}, set()
    for line in lines[1:-1]:
        if not line.strip():
            continue
        head = HEADER.fullmatch(line)
        if head:
            name, h = head.groups()
            require(name in expected and name not in seen, name)
            data = expected[name]
            require(sha256(data).hexdigest() == h and not ESCAPE.search(data), name)
            seen[name] = 0
            continue
        m = REPORT.fullmatch(line)
        require(m and seen, line)
        theorem, deps = m.groups()
        require(theorem not in reports, theorem)
        reports.add(theorem)
        require(not deps or set(deps.split(", ")) <= STD, line)
        seen[name] += 1
    require(len(reports) == count and expected.keys() == seen.keys(), log)
    for name, data in expected.items():
        require(seen[name] == data.count(b"#print axioms ") > 0, name)


def check_panels(log, count, version):
    lines = log.read_text(encoding="utf-8").splitlines()
    require(lines[0] == version and lines[-1] ==
            f"PASS {count} reports across 43 modules. 12 compiled Boolean decisions "
            "with matching named dependencies.", log)
    expected = panels.graph(["Results", "Rose", "Negative"])
    recorded = {}
    for old in ("Complete.log", "Examples.log"):
        for line in (PANELS / old).read_text(encoding="utf-8").splitlines():
            if m := PANEL.fullmatch(line):
                recorded[m[1]] = (m[2], m[3])
    total, seen = 0, set()
    for line in lines[1:-1]:
        m = PANEL.fullmatch(line)
        require(m and m[1] not in seen, line)
        name, checks, h = m.groups()
        require(recorded.get(name) == (checks, h) and digest(panels.source(name)) == h, name)
        total += int(checks)
        seen.add(name)
    require(seen == expected.keys() == recorded.keys() and total == count, log)


def audit():
    meta = json.loads((HERE / "verification.json").read_text(encoding="utf-8"))
    for p, h in meta["sha256"].items():
        require(digest(ROOT / p) == h, p)
    previous = json.loads((BASE / "verification.json").read_text(encoding="utf-8"))
    require(previous["mathlib"] == meta["mathlib"] and previous["lean"] == meta["lean"], "toolchain")
    for p, h in previous["source_sha256"].items():
        require(digest(ROOT / p) == h, p)
    source = {p.name: p.read_bytes() for p, _ in extension_order()}
    old = {name: (BASE / name).read_bytes() for name in previous["input_sha256"] if name != "Ranks.lean"}
    old["Ranks.lean"] = rank_source()
    require({p: sha256(data).hexdigest() for p, data in old.items()} == previous["input_sha256"], "ranks")
    for name, data in [("Native", old), ("Extensions", source)]:
        item = meta[name]
        require(item["modules"] == len(data), name)
        check_reports(HERE / (name + ".log"), data, item["reports"], meta["lean"])
        print(f"{name}: {len(data)} inputs, {item['reports']} standard axiom reports")
    check_panels(HERE / "Panels.log", meta["Panels"]["reports"], meta["lean"])
    print("Panels: 43 inputs, 234 reports, 12 compiler-trusted decisions")
    print("PASS recorded inputs and logs. This audit alone does not invoke Lean.")
    return meta


def replay(args, meta):
    cmd = [args.lean] if args.lean else ["lean", "+leanprover/lean4:v4.33.0"]
    version = subprocess.check_output(cmd + ["--version"], encoding="utf-8").strip()
    print(version, flush=True)
    require("version 4.33.0," in version, version)
    extra = native.library_paths(args.mathlib_root)
    with tempfile.TemporaryDirectory(prefix="WedgeVerify-") as tmp:
        scratch = Path(tmp)
        ranks = scratch / "Ranks.lean"
        ranks.write_bytes(rank_source())
        total = native.check(cmd, ranks, scratch, emit=True)
        total += native.check_group(native.BRIDGES, cmd, scratch, (), args.jobs)
        for group in native.ANALYSIS:
            total += native.check_group(group, cmd, scratch, extra, args.jobs)
        require(total == meta["Native"]["reports"], "baseline reports")
        print(f"Checked {total} axiom reports including Mathlib modules.", flush=True)

        def build(file, dependencies):
            for dep in dependencies:
                dep.result()
            return native.check(cmd, file, scratch, emit=True, extra=extra)

        tasks = {}
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for p, deps in extension_order():
                tasks[p.stem] = pool.submit(build, p, [tasks[d] for d in deps])
            n = sum(f.result() for f in tasks.values())
        require(n == meta["Extensions"]["reports"], "extension reports")
        print(f"Checked {n} axiom reports for the new modules.", flush=True)
    if args.panels:
        subprocess.run([sys.executable, "-B", str(PANELS / "rebuild.py"), "--examples",
                        "--mathlib-root", str(args.mathlib_root.resolve()), "--jobs", str(args.jobs)],
                       check=True)
    print("PASS fresh Lean replay" + (" with panel examples" if args.panels else " of timed identification"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mathlib-root", type=Path, help="also rebuild the timed proofs with this Mathlib cache")
    cli.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    cli.add_argument("--lean", help="explicit path to lean 4.33.0 for timed proofs")
    cli.add_argument("--panels", action="store_true", help="also replay the separate drawing project")
    args = cli.parse_args()
    if args.panels and not args.mathlib_root:
        cli.error("--panels needs --mathlib-root")
    meta = audit()
    if args.mathlib_root:
        replay(args, meta)


if __name__ == "__main__":
    main()

