"""Read-only source/claim audit; does not execute any optical calculation."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
OUT = RESULTS / "t5_sprint_2026_09_17/audit.json"
CANVAS = Path("C:/Users/josep/.cursor/projects/c-Users-josep-Dropbox-Babcanec-Works-Mathematics/canvases/wedge-finish-line.canvas.tsx")
REPORTS = {
    "t5_affine_extremum_2026_09_17/controls.json": 82,
    "t5_buffered_exchange_2026_09_17/controls.json": 180,
    "t5_horizon_2026_09_17/controls.json": 68,
    "t5_terminal_rotor_2026_09_17/t5_terminal_rotor_control.json": 80,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    if OUT.exists():
        raise FileExistsError("Preserve the frozen sprint audit")
    bindings = []
    for name, count in REPORTS.items():
        data = read(RESULTS / name)
        assert data["check_count"] == count == len(data["checks"])
        assert all(row.get("passed", row.get("pass", False)) for row in data["checks"]), name
        assert not data.get("error"), name
        assert data.get("failure_count", 0) == 0, name
        for logical, expected in data["source_sha256"].items():
            target = ROOT / logical.replace("\\", "/")
            assert sha(target) == expected, (name, logical)
            bindings.append(dict(report=name, path=logical, sha256=expected))
    assert sum(REPORTS.values()) == 410
    old_status = read(RESULTS / "t5_sprint_2026_09_17/prior_status/manifest.json")
    snapshots = {}
    for row in old_status:
        target = Path(row["snapshot"])
        assert sha(target) == row["sha256"]
        snapshots[str(Path(row["source"]).resolve()).lower()] = target
    assert len(snapshots) == 4
    preceding = read(RESULTS / "regular_attack_2026_09_17/final_audit.json")
    preservation = []
    for logical, expected in preceding["artifact_hashes"].items():
        source = Path(logical)
        key = str(source.resolve()).lower()
        target = snapshots.get(key, source)
        assert sha(target) == expected, (logical, str(target))
        preservation.append(dict(logical_path=logical, verified_path=str(target),
                                 historical_snapshot=key in snapshots, sha256=expected))
    notes = [ROOT / f"paper/T5_{name}_2026_09_17.md" for name in (
        "AFFINE_EXTREMUM_COVER", "BUFFERED_EXCHANGE", "FINITE_HORIZON",
        "TERMINAL_ROTOR_REDUCTION", "SPRINT_VERDICT")]
    scripts = [ROOT / f"experiments/{name}.py" for name in (
        "t5_affine_extremum_cover_controls", "t5_buffered_exchange_controls",
        "t5_finite_horizon_controls", "t5_terminal_rotor_control", "t5_sprint_audit")]
    for script in scripts:
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            assert not any(m.startswith(("risley_lattice", "reverse_problem", "forward_problem", "paper.")) for m in modules)
    links = 0
    for note in notes + [ROOT / "HANDOFF.md", ROOT / "paper/FINISH_LINE.md"]:
        body = note.read_text(encoding="utf-8")
        for linked in re.findall(r'\]\(([^)]+)\)', body):
            linked = linked.strip("<>")
            if "://" not in linked and not linked.startswith("#"):
                assert (note.parent / linked.split("#")[0]).exists(), (note, linked)
                links += 1
    canvas = CANVAS.read_text(encoding="utf-8")
    assert re.findall(r'id: "(T\d+)"', canvas) == [f"T{i}" for i in range(1,11)]
    assert 'status: "OPEN · sprint gate not passed"' in canvas
    assert 'status: "Deferred until T1–T9"' in canvas
    assert 'from "cursor/canvas"' in canvas and canvas.count("import ") == 1
    assert not any(term in canvas for term in ("fetch(", "linear-gradient", "radial-gradient", "boxShadow"))
    for linked in re.findall(r'proof: "([^"]+)"', canvas):
        assert (ROOT / linked).is_file()
    verdict = notes[-1].read_text(encoding="utf-8")
    assert "T5 remains open. No remaining major target was crossed off." in verdict
    assert "total 410" in verdict
    current = notes + scripts + [ROOT / "HANDOFF.md", ROOT / "DIARY.md", ROOT / "paper/FINISH_LINE.md", CANVAS]
    result = dict(passed=True, T5_closed=False, major_targets_crossed_off=0,
                  primary_exact_controls=410, primary_reports_verified=len(REPORTS),
                  source_binding_count=len(bindings), bindings=bindings,
                  preceding_artifact_binding_count=len(preservation),
                  preceding_artifacts_verified=preservation,
                  historical_status_snapshots=4,
                  source_files_parsed=len(scripts), local_links_verified=links,
                  optical_evaluations=0, optical_inverse_decisions=0, archive_inputs=0,
                  existing_control_reruns=0,
                  canvas_content_and_target_checks_passed=True,
                  canvas_host_render_or_typescript_check_performed=False,
                  scope="Source provenance, syntax and fixed-gate verdict consistency; not an optical inverse test or automatic verification of the analytic proofs.",
                  proof_review_record={
                      "affine_atlas": "Root independently reviewed full proof; no substantive findings.",
                      "buffered_exchange": "Root and global_geometry independently reviewed full proof; no findings.",
                      "finite_horizon": "global_geometry and observability independently checked paired ideals, delayed-information family and domain qualifications; no findings.",
                      "terminal_rotor": "Root independently reviewed exact branches, noisy convex intersection, rank rescaling and quartic limit; no substantive findings."
                  },
                  source_sha256={str(path):sha(path) for path in current},
                  report_sha256={name:sha(RESULTS/name) for name in REPORTS})
    with OUT.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(json.dumps({key:value for key,value in result.items() if key not in
        ("bindings", "preceding_artifacts_verified", "proof_review_record", "source_sha256", "report_sha256")}))


if __name__ == "__main__":
    main()
