"""Check the archived evidence. Run from the repository root: python -B tests/check_evidence.py

Verifies the hashes of the archived sources and of the inputs of the drawing study, the saved proof
logs with the fold certificate, and the two receipts in examples/decision. It does not compile Lean
and does not repeat a search. Only the standard library is needed.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "studies" / "research" / "full18"
DECISION = ROOT / "examples" / "decision"
DRAWINGS = "research/full18/realistic_shape_2026_12_22/"
NOT_OURS = {DRAWINGS + "external/S%d.png" % k for k in (1, 2, 3, 4)} | {DRAWINGS + "profile_data/panel%d.png" % k for k in (1, 2, 3, 4)}
os.environ["PYTHONUTF8"] = "1"                            # the archived scripts print mathematical symbols


def require(ok, message):
    if not ok:
        raise SystemExit("FAILED: " + message)


def archived_sources():
    rows = json.loads((FULL / "SOURCE_SNAPSHOT.json").read_text(encoding="utf-8-sig"))["files"]
    for row in rows:
        data = (FULL / row["path"]).read_bytes()
        require(len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"], "changed file " + row["path"])
    require(len(rows) == 964, "unexpected number of archived sources")
    print("Archived sources: %d files match their hashes." % len(rows), flush=True)


def drawing_inputs():
    """Eight of the 178 inputs are copies of published figures and are not distributed."""
    rows = [line.split("  ", 1) for line in (ROOT / "studies/tools/scan_reconstruction.sha256").read_text(encoding="utf-8").splitlines()]
    here = [(digest, name) for digest, name in rows if name not in NOT_OURS]
    for digest, name in here:
        require(hashlib.sha256((ROOT / "studies" / name).read_bytes()).hexdigest() == digest, "changed file " + name)
    require((len(rows), len(here)) == (178, 170), "unexpected number of inputs")
    print("Inputs of the drawing study: %d files match their hashes." % len(here), flush=True)


def run(*argv):
    subprocess.run([sys.executable, "-B", *argv], cwd=ROOT, check=True)


def decide(spots, receipt):
    p = subprocess.run([sys.executable, "-B", "-S", "-m", "risley.decide", str(spots), "--verify", str(receipt)], cwd=ROOT, stdout=subprocess.PIPE)
    return p.returncode, json.loads(p.stdout)


def receipts():
    for name, receipt, answer in (("scan", "witness", "YES"), ("conflict", "exclusion", "NO")):
        _, got = decide(DECISION / f"{name}.json", DECISION / f"{receipt}.json")
        require(got == {"verified": True, "status": answer}, name)
        print("Receipt for %s: %s, verified." % (name, answer), flush=True)
    with TemporaryDirectory() as folder:
        changed = Path(folder) / "changed.json"
        data = json.loads((DECISION / "scan.json").read_text(encoding="utf-8"))
        data["observations"][0][0] = 1000
        changed.write_text(json.dumps(data), encoding="utf-8")
        code, got = decide(changed, DECISION / "witness.json")
        require(code == 1 and got["verified"] is False, "a receipt accepted a moved spot")
    print("A receipt with one moved spot is rejected.")


if __name__ == "__main__":
    archived_sources()
    drawing_inputs()
    run("proofs/check.py")
    receipts()
    print("PASS")
