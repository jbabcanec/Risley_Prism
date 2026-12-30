"""Replay the clock-free compression proofs with Lean 4.33.0 and a built Mathlib.

Pass --mathlib-root for a prebuilt project or unpacked cache. Without it, use
~/lean/risley when available, otherwise unpack the local cache in a temporary
directory outside the repository. No network fetch or repository build is run.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
TOOLCHAIN = "leanprover/lean4:v4.33.0"
AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
TARGETS = {
    "Compression.lean": {"regular_compression", "angular_compression",
                         "parity_crossing", "radius_compression",
                         "compression_from_normalization"},
    "SingularCompression.lean": {"local_arc", "embedded_param", "develop_coordinates",
                                 "relative_factor", "singular_factor", "trace_of_charts",
                                 "branch_identity", "join_arcs", "singular_lift",
                                 "singular_compression", "singular_radius_compression"},
    "LineAnalytic.lean": {"regular_ray", "segment_factor", "segment_compression",
                          "open_segment_compression"},
    "Rigidity.lean": {"transverse_rigidity"},
    "HalfStep.lean": {"half_cover", "half_match", "half_parameters", "half_rigidity"},
    "SharpUpper.lean": {"winding_asymptotic", "fixed_ratio_asymptotic"},
    "SharpExamples.lean": {"cyl_minimum", "cyl_fixed_sharp", "cyl_uniform_sharp",
                           "cyl_unrestricted_sharp", "cyl_no_return"},
    "SharpConstants.lean": {"sharp_winding_coefficient", "sharp_ratio_coefficient",
                            "sharp_unrestricted_coefficient"},
    "AmbientSharp.lean": {"amb_lipschitz", "amb_length", "amb_fixed_sharp",
                          "amb_uniform_sharp", "amb_unrestricted_sharp"},
}
REPORT = re.compile(r"'PhaseScan\.([\w.]+)' depends on axioms: \[([^\]]*)\]")


def tool_dir():
    elan = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan"))
    prefix = elan / "toolchains" / TOOLCHAIN.replace("/", "--").replace(":", "---")
    if not (prefix / "bin").is_dir():
        raise RuntimeError(f"Missing local Lean toolchain {TOOLCHAIN}")
    return prefix / "bin"


def libraries(root):
    lake = root.resolve() / ".lake"
    parents = [root.resolve()]
    if (lake / "packages").is_dir():
        parents += sorted(p for p in (lake / "packages").iterdir() if p.is_dir())
    return [p / ".lake/build/lib/lean" for p in parents]


@contextmanager
def mathlib(root, scratch, tools):
    paths = libraries(root or Path.home() / "lean/risley")
    if not any((p / "Mathlib.olean").is_file() for p in paths):
        if root is not None:
            raise RuntimeError(f"Mathlib.olean missing in {root}")
        cache = Path(os.environ.get("MATHLIB_CACHE_DIR", Path.home() / ".cache/mathlib"))
        archives = sorted(cache.glob("*.ltar"))
        if not archives:
            raise RuntimeError("No local Mathlib cache. Pass --mathlib-root with a built project.")
        tool = shutil.which("leantar", path=str(tools))
        if not tool:
            raise RuntimeError("leantar missing in the pinned Lean toolchain")
        archive_list = "".join(str(p.resolve()) + "\n" for p in archives)
        subprocess.run([tool, "--jobs", "4", "-C", str(scratch), "-x", "-"],
                       input=archive_list.encode("utf-8"), cwd=scratch, check=True)
        paths = libraries(scratch)
        if not any((p / "Mathlib.olean").is_file() for p in paths):
            raise RuntimeError("Cache did not provide Mathlib.olean")
    yield os.pathsep.join(str(p) for p in paths if p.is_dir())


def check(lean, file, required, scratch, env):
    raw = file.read_bytes()
    text = raw.decode("utf-8")
    code = re.sub(r"/-.*?-/|--[^\n]*", "", text, flags=re.DOTALL)
    if re.search(r"(?m)^\s*(?:axiom|unsafe|set_option)\b|\b(?:sorry|admit|native_decide)\b", code):
        raise RuntimeError(f"Unsupported proof directive in {file.name}")
    public = re.findall(r"^theorem\s+([\w.]+)", text, flags=re.MULTILINE)
    expected = re.findall(r"^#print axioms PhaseScan\.([\w.]+)$", text, flags=re.MULTILINE)
    if sorted(public) != sorted(expected) or len(expected) != len(set(expected)) or not required <= set(public):
        raise RuntimeError(f"Public theorem or axiom report missing from {file.name}")
    local = scratch / file.name
    local.write_bytes(raw)
    # Build each module from these bytes. Subsequent imports use this fresh directory.
    options = ["-o", file.stem + ".olean"]
    run = subprocess.run([lean, "-j", "1", *options, local.name], cwd=scratch, env=env, text=True,
                         encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    seen = []
    for line in run.stdout.splitlines():
        if not line.strip():
            continue
        hit = REPORT.fullmatch(line)
        if not hit or not set(hit[2].split(", ")) <= AXIOMS:
            raise RuntimeError(f"Unexpected Lean output for {file.name}\n{run.stdout}")
        seen.append(hit[1])
    if run.returncode or seen != expected or raw != local.read_bytes() or raw != file.read_bytes():
        raise RuntimeError(f"Verification failed or input changed for {file.name}")
    print(f"{file.name}  {len(seen)} checks  SHA256 {hashlib.sha256(raw).hexdigest()}")
    print(run.stdout.strip(), flush=True)
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mathlib-root", type=Path, help="Project root containing .lake")
    args = parser.parse_args()
    tools = tool_dir()
    lean = shutil.which("lean", path=str(tools))
    if not lean:
        raise RuntimeError("Lean executable missing from pinned toolchain")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    if "version 4.33.0," not in version:
        raise RuntimeError(version)
    print(version, flush=True)
    with tempfile.TemporaryDirectory(prefix="WedgeCompression-") as work:
        scratch = Path(work)
        with mathlib(args.mathlib_root, scratch, tools) as path:
            env = dict(os.environ, LEAN_PATH=str(scratch) + os.pathsep + path)
            total = sum(check(lean, HERE / name, required, scratch, env)
                        for name, required in TARGETS.items())
            if any((scratch / name).read_bytes() != (HERE / name).read_bytes() for name in TARGETS):
                raise RuntimeError("A proof source changed during the replay")
    print(f"PASS  {total} axiom reports across {len(TARGETS)} proofs")


if __name__ == "__main__":
    main()
