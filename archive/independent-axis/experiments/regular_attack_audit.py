"""Read-only provenance/syntax audit of the regular mathematical attack.

Does not run proof controls, optical models, inverse solvers or archive inputs.
"""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
DEST = RESULTS / "regular_attack_2026_09_17/final_audit.json"
CANVAS = Path("C:/Users/josep/.cursor/projects/c-Users-josep-Dropbox-Babcanec-Works-Mathematics/canvases/wedge-finish-line.canvas.tsx")
PRIMARY = {
    "regular_optical_bounds_2026_09_17/regular_optical_bounds_control_reviewed.json": ("check_count", 45),
    "regular_coupled_2026_09_17/controls.json": ("total_checks", 113),
    "regular_attack_2026_09_17/cubic_noise_controls.json": ("checks_passed", 39),
    "regular_decision_2026_09_17/controls.json": ("checks_passed", 115),
    "regular_signed_cone_2026_09_17/regular_signed_cone_control.json": ("check_count", 32),
}
REVIEWS = (
    "regular_coupled_2026_09_17/review_v2.json",
    "regular_attack_2026_09_17/geometry_readonly_review.json",
    "regular_attack_2026_09_17/cone_readonly_review.json",
    "regular_attack_2026_09_17/observability_readonly_review.json",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    if DEST.exists():
        raise FileExistsError("Preserve the frozen audit report")
    bindings, report_rows = [], []
    reports = list(PRIMARY) + list(REVIEWS)
    for name in reports:
        data = read(RESULTS / name)
        assert data.get("passed", True), name
        assert not data.get("failures", []), name
        assert not data.get("findings", []), name
        if "checks" in data:
            assert all(row["passed"] for row in data["checks"]), name
        if name in PRIMARY:
            key, expected_count = PRIMARY[name]
            assert data[key] == expected_count, name
            if "checks" in data:
                assert len(data["checks"]) == expected_count, name
        for logical, expected_hash in data["source_sha256"].items():
            target = ROOT / logical.replace("\\", "/")
            historical = False
            if name == "regular_coupled_2026_09_17/controls.json" and logical == "paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md":
                target = RESULTS / "regular_coupled_2026_09_17/proof_initial.md"
                historical = True
            assert sha(target) == expected_hash, (name, logical, str(target))
            bindings.append(dict(report=name, logical_path=logical,
                                 verified_path=str(target), historical=historical,
                                 sha256=expected_hash))
        report_rows.append(dict(path=name, sha256=sha(RESULTS / name),
                                primary_controls=PRIMARY[name][1] if name in PRIMARY else None))
    assert sum(value[1] for value in PRIMARY.values()) == 344

    # Preserve every exact historical artifact bound by the preceding audit,
    # substituting saved old bytes only for the four deliberately living files.
    prior_manifest = read(RESULTS / "regular_attack_2026_09_17/prior_status/manifest.json")
    prior_sources = {}
    for row in prior_manifest:
        saved = Path(row["snapshot"])
        assert sha(saved) == row["sha256"]
        prior_sources[str(Path(row["source"]).resolve()).lower()] = saved
    assert len(prior_sources) == 4
    preceding = read(RESULTS / "attack_observation_2026_09_17/continuation_audit.json")
    historical_bindings = []
    for logical, expected_hash in preceding["artifact_hashes"].items():
        original = Path(logical)
        key = str(original.resolve()).lower()
        target = prior_sources.get(key, original)
        assert sha(target) == expected_hash, (logical, str(target))
        historical_bindings.append(dict(logical_path=logical, verified_path=str(target),
                                        historical_snapshot=key in prior_sources,
                                        sha256=expected_hash))

    notes = [ROOT / f"paper/REGULAR_{name}_2026_09_17.md" for name in
             ("OPTICAL_BOUNDS", "COUPLED_EXCLUSION", "CUBIC_NOISE", "DECISION_THEORY", "SIGNED_CONE", "ATTACK_SYNTHESIS")]
    scripts = [ROOT / "experiments" / name for name in (
        "regular_optical_bounds_control.py", "regular_coupled_exclusion_controls.py",
        "regular_cubic_noise_controls.py", "regular_decision_theory_controls.py",
        "regular_signed_cone_control.py", "regular_attack_audit.py")]
    for script in scripts:
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            assert not any(module.startswith(("risley_lattice", "reverse_problem", "forward_problem", "paper.")) for module in modules), (script, modules)
    link_count = 0
    for note in notes + [ROOT / "paper/FINISH_LINE.md", ROOT / "HANDOFF.md"]:
        for linked in re.findall(r'\]\(([^)]+)\)', note.read_text(encoding="utf-8")):
            linked = linked.strip("<>")
            if "://" not in linked and not linked.startswith("#"):
                target = note.parent / linked.split("#")[0]
                assert target.exists(), (note, linked)
                link_count += 1
    canvas = CANVAS.read_text(encoding="utf-8")
    assert re.findall(r'id: "(T\d+)"', canvas) == [f"T{i}" for i in range(1, 11)]
    assert 'status: "Deferred until T1–T9"' in canvas
    assert 'from "cursor/canvas"' in canvas and canvas.count("import ") == 1
    assert not any(term in canvas for term in ("fetch(", "linear-gradient", "radial-gradient", "boxShadow"))
    for linked in re.findall(r'proof: "([^"]+)"', canvas):
        assert (ROOT / linked).is_file(), linked
    synthesis = notes[-1].read_text(encoding="utf-8")
    assert "344 primary controls" in synthesis
    assert "fourteen nonlinear" in synthesis and "still open" in synthesis
    artifact_paths = notes + scripts + [ROOT / "HANDOFF.md", ROOT / "DIARY.md", ROOT / "paper/FINISH_LINE.md", CANVAS,
        RESULTS / "regular_attack_2026_09_17/initial_audit_source.py",
        RESULTS / "regular_attack_2026_09_17/initial_audit_failure.json"]
    result = dict(passed=True, primary_exact_controls=344, reports_verified=len(reports),
                  source_binding_count=len(bindings), bindings=bindings, reports=report_rows,
                  preceding_artifact_binding_count=len(historical_bindings),
                  preceding_artifacts_verified=historical_bindings,
                  prior_living_status_snapshots=4,
                  python_sources_parsed=len(scripts), local_links_verified=link_count,
                  canvas_content_and_targets_checked=True,
                  canvas_host_render_or_typescript_check_performed=False,
                  optical_evaluations=0, inverse_decisions=0, archive_input_reads=0,
                  control_reruns=0, complete_optical_solver_claimed=False,
                  scope="Source provenance, syntax and statement consistency. Independent analytic reviews are linked separately; this is not a new optical performance test or full proof formalization.",
                  artifact_hashes={str(path): sha(path) for path in artifact_paths})
    with DEST.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key not in
                      ("bindings", "reports", "preceding_artifacts_verified", "artifact_hashes")}))


if __name__ == "__main__":
    main()
