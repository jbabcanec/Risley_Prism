"""Read-only checks for the public research tree and optional local artifacts.

Usage from the repository root:
    python -B tools/audit_repository.py
    python -B tools/audit_repository.py --local --json
    python -B tools/audit_repository.py --local --hash-large

Only the last command reads the content of the historical multi-GB outputs.
No dependency beyond Python 3.10+ and Git. Exit 1 identifies a failed check.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "research/full18"
NUMERICS = ("independent_snell", "check_optical_limits", "interval_replay",
            "replay_vector", "alias_retest")

# What may not be public. LOCAL_ONLY.md gives the reasons and .gitignore has the same rules.
NOTE = ("# %s\n\nThis folder holds %s. It is private until the paper is submitted. "
        "[What stays private](../LOCAL_ONLY.md) lists everything that is not on GitHub.\n\n"
        "The [current work](../README.md) and the [proofs](../docs/proofs.md) are public.\n")
NOTES = {"manuscript/README.md": NOTE % ("Manuscript", "the paper"),
         "review/README.md": NOTE % ("Review", "the review of the paper")}
OLD = "archive/independent-axis/"
FIGURES = "research/full18/realistic_shape_2026_12_22/"
PRIVATE = (
    "manuscript/", "review/", "archive/frozen-paper/", "archive/optics-drafts/",
    "research/full18/audit_2026_12_29/README.md",
    "archive/recovery/", "archive/scratch/", "archive/python-cache/",
    "docs/references/References/",
    FIGURES + "Field_Tests.html", *(f"{FIGURES}external/S{i}.png" for i in range(1, 5)),
    *(f"{FIGURES}profile_data/panel{i}.png" for i in range(1, 5)),
    OLD + "experiments/results/lisa_2026_",
    OLD + "experiments/global_exclusion_continue_2026_11_01/runtime/",
    "research/full18/unknown_times_2026_12_30/",
    ".claude/", ".codex-deps/",
    # the same material under its names from before December 24
    "00_START_HERE/", "paper_optics/", "resources/References/", "tmp/", "local_recovery/",
    "experiments/results/lisa_2026_", "experiments/global_exclusion_continue_2026_11_01/runtime/",
)


def private(path):
    """True for a path that may not be public. GitHub has a note under the two names in NOTES."""
    return path.startswith(PRIVATE) and path not in NOTES


def git(*args, data=None):
    proc = subprocess.run(
        ["git", *args], cwd=ROOT, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        input=data, stdout=subprocess.PIPE, check=True,
    )
    return proc.stdout


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tab_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def inventory(records, base, check_hash, errors):
    verified = 0
    paths = set()
    for row in records:
        name = row["path"]
        path = base / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            errors.append(f"Out-of-tree path in manifest: {name}")
            continue
        if name in paths:
            errors.append(f"Duplicate path in manifest: {name}")
            continue
        paths.add(name)
        try:
            if path.stat().st_size != int(row["bytes"]):
                errors.append(f"Size mismatch: {name}")
            elif check_hash and sha256(path) != row["sha256"]:
                errors.append(f"Digest mismatch: {name}")
            else:
                verified += 1
        except OSError as exc:
            errors.append(f"{name}: {exc}")
    return {"verified": verified, "expected": len(records),
            "bytes_listed": sum(int(row["bytes"]) for row in records),
            "check": "SHA-256 and size" if check_hash else "size only"}


def paper(errors):
    current = ROOT / "archive/frozen-paper"
    manifest = current / "FILES.tsv"
    result = inventory(tab_rows(manifest), current, True, errors)
    with zipfile.ZipFile(current / "Risley_LaTeX.zip") as z:
        bad = z.testzip()
        if bad:
            errors.append(f"Manuscript ZIP failed CRC: {bad}")
        members = 0
        for name in z.namelist():
            if name.endswith("/"):
                continue
            if ".." in Path(name).parts or Path(name).is_absolute():
                errors.append(f"Unsafe ZIP member: {name}")
                continue
            if name.startswith("notes/"):
                path = FULL / name[len("notes/"):]
            else:
                path = current / ("BUILD.txt" if name == "README.txt" else name)
            if path.read_bytes() != z.read(name):
                errors.append(f"Manuscript archive differs: {name}")
            else:
                members += 1
        result["identical_archive_members"] = members
    return result


def working_file(base, name):
    """Reject ambiguous Windows and POSIX names and links outside the edition."""
    for part in name.split("/"):
        if (not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part)
                or part.endswith(".")
                or re.fullmatch(r"CON|PRN|AUX|NUL|COM\d|LPT\d", part.split(".")[0], re.I)):
            raise ValueError(f"Unsafe relative path {name!r}")
    path = base / name
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected an in-place regular file at {name!r}")
    return path


def working_manifest(base):
    manifest = working_file(base, "SHA256SUMS.txt")
    entries, seen = {}, set()
    for number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise ValueError(f"Malformed SHA256SUMS.txt line {number}")
        digest, name = match.groups()
        if name.casefold() in seen:
            raise ValueError(f"Duplicate manuscript path {name!r}")
        seen.add(name.casefold())
        entries[name] = (working_file(base, name), digest)
    required = {"main.tex", "BUILD.txt", "Risley_Paper.pdf", "Risley_Working.docx",
                "Risley_LaTeX.zip", "Audit.md", "Verification.md", "checks/plot_alias.py",
                "checks/JointFiniteChecks.lean", "checks/JointFiniteChecks.out",
                "checks/TheoremOne.check", "checks/VerifiedTiming.check", "checks/FlowRigidity.check",
                "checks/timed.log", "checks/manuscript.diff"}
    required.update(f"checks/{stem}.{ext}" for stem in NUMERICS for ext in ("py", "log"))
    for folder, count in (("figures", 20), ("data", 8)):
        files = {p.relative_to(base).as_posix() for p in (base / folder).rglob("*") if p.is_file()}
        if len(files) != count:
            raise ValueError(f"Expected {count} {folder} files, found {len(files)}")
        required.update(files)
    if entries.keys() != required:
        raise ValueError(f"Manifest mismatch, missing {sorted(required - entries.keys())}, "
                         f"unexpected {sorted(entries.keys() - required)}")
    return entries


def working_zip(entries):
    expected = {"main.tex", "BUILD.txt", "checks/plot_alias.py"}
    expected.update(name for name in entries if name.startswith(("data/", "figures/")))
    with zipfile.ZipFile(entries["Risley_LaTeX.zip"][0]) as z:
        members = z.infolist()
        # Exact equality and cardinality also reject directories, traversal and duplicates.
        if len(members) != 31 or {m.orig_filename for m in members} != expected:
            raise ValueError("Working ZIP must contain exactly the 31 build files")
        for info in members:
            path = entries[info.orig_filename][0]
            if (info.filename != info.orig_filename or stat.S_ISLNK(info.external_attr >> 16)
                    or info.file_size != path.stat().st_size):
                raise ValueError(f"Invalid ZIP member {info.orig_filename!r}")
            # Reading each whole member verifies its CRC before comparing bytes.
            if z.read(info) != path.read_bytes():
                raise ValueError(f"Working ZIP differs from {info.filename}")
        return len(members)


def working_paper(errors):
    result = {"expected": 53, "verified": 0, "identical_archive_members": 0}
    try:
        entries = working_manifest(ROOT / "manuscript/edition")
        for name, (path, digest) in entries.items():
            if sha256(path) != digest:
                errors.append(f"Working manuscript digest mismatch: {name}")
            else:
                result["verified"] += 1
        if result["verified"] == len(entries):
            result["identical_archive_members"] = working_zip(entries)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        errors.append(f"Working manuscript: {exc}")
    return result


def audit(args):
    errors = []
    report = {"head": git("rev-parse", "HEAD").decode().strip()}
    index = {s.decode() for s in git("ls-files", "-z").split(b"\0") if s}
    report["git"] = {
        "indexed": len(index),
        "untracked": git("ls-files", "-z", "--others", "--exclude-standard").count(b"\0"),
        "staged": git("diff", "--cached", "--name-only", "-z").count(b"\0"),
        "unstaged": git("diff", "--name-only", "-z").count(b"\0"),
    }
    frozen = json.loads((FULL / "SOURCE_SNAPSHOT.json").read_text(encoding="utf-8-sig"))["files"]
    report["frozen"] = inventory(frozen, FULL, True, errors)
    for row in frozen:
        if "research/full18/" + row["path"] not in index:
            errors.append("Frozen source missing from Git index: " + row["path"])
    large = tab_rows(ROOT / "docs/storage/large-files.tsv")
    for row in large:
        if row["path"].startswith("experiments/"):
            row["path"] = "archive/independent-axis/" + row["path"]
    local = tab_rows(FULL / "LOCAL_OUTPUTS.tsv")
    expected = {row["path"] for row in large + local}
    for path in sorted(index):
        if path in expected or private(path):
            errors.append(f"Private or large file indexed: {path}")
    for path in sorted(index & NOTES.keys()):
        if git("show", ":" + path).decode() != NOTES[path]:
            errors.append(f"Private guide indexed: {path}")
    probes = expected | {"review/README.md", "manuscript/README.md", "manuscript/edition/main.tex",
                         "research/full18/audit_2026_12_29/README.md", FIGURES + "Field_Tests.html",
                         FIGURES + "external/S1.png", FIGURES + "profile_data/panel1.png",
                         "archive/frozen-paper/main.tex", "tmp/review.bundle", "local_recovery/backup.zip",
                         "experiments/results/lisa_2026_12_24/private.csv",
                         "resources/References/reference.pdf", "docs/references/References/reference.pdf",
                         "archive/recovery/backup.zip", "archive/independent-axis/experiments/results/lisa_2026_12_24/private.csv"}
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=ROOT,
        input=b"".join(p.encode() + b"\0" for p in sorted(probes)), stdout=subprocess.PIPE,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError("git check-ignore failed")
    ignored = {s.decode() for s in result.stdout.split(b"\0") if s}
    errors.extend(f"Missing ignore rule: {p}" for p in sorted(probes - ignored))
    report["ignore_checks"] = {"ignored": len(ignored), "expected": len(probes)}
    if args.local:
        report["large_outputs"] = inventory(large, ROOT, args.hash_large, errors)
        report["review_outputs"] = inventory(local, ROOT, True, errors)
        report["paper"] = paper(errors)
        report["working_paper"] = working_paper(errors)
        start = ROOT / "review/README.md"
        report["private_index"] = start.is_file() and bool(start.read_text(encoding="utf-8-sig").strip())
        if not report["private_index"]:
            errors.append("Missing or empty private review index at review/README.md")
    report["errors"] = errors
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for key, value in report.items():
            if key != "errors":
                print(key, value)
        for error in errors:
            print(error, file=sys.stderr)
        print("FAILED" if errors else "PASS")
    return int(bool(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="require the authors' local outputs and paper")
    parser.add_argument("--hash-large", action="store_true", help="read all historical outputs (11.25 GB)")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args()
    if options.hash_large and not options.local:
        parser.error("--hash-large requires --local")
    try:
        sys.exit(audit(options))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        sys.exit(f"Audit failed: {exc}")
