"""Read-only provenance/syntax audit of this mathematical pass; no optics."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
OUTPUT = RESULTS / "attack_observation_2026_09_17/continuation_audit.json"
CANVAS = Path("C:/Users/josep/.cursor/projects/c-Users-josep-Dropbox-Babcanec-Works-Mathematics/canvases/wedge-finish-line.canvas.tsx")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserve the existing audit")
    reports = [
        "attack_finite_data_2026_09_17/finite_grid_topological_controls.json",
        "attack_optical_separators_2026_09_17/optical_separators_control.json",
        "attack_observation_2026_09_17/separators_control.json",
        "attack_observation_2026_09_17/separators_review_v2.json",
        "attack_observation_2026_09_17/contraction_controls.json",
        "attack_observation_2026_09_17/independent_review.json",
    ]
    bindings = []
    data = []
    for name in reports:
        report = json.loads((RESULTS / name).read_text(encoding="utf-8"))
        data.append(report)
        for path, expected in report.get("source_sha256", report.get("source_hashes", {})).items():
            target = ROOT / path
            historical = False
            if name.endswith("/separators_control.json") and path == "paper/ATTACK_OBSERVATION_SEPARATORS_2026_09_17.md":
                target = RESULTS / "attack_observation_2026_09_17/observation_separators_initial.md"
                historical = True
            assert sha(target) == expected, (name, path)
            bindings.append(dict(report=name, logical_path=path,
                                 verified_path=target.relative_to(ROOT).as_posix(),
                                 historical_snapshot=historical, sha256=expected))
    finite, optical, lag, corrected, contraction, independent = data
    assert finite["checks_passed"] == 113
    assert optical["passed"] and optical["check_count"] == 48
    assert lag["total_checks"] == 225 and not lag["failures"]
    assert contraction["passed"]
    assert sum(contraction[k] for k in ("root_scalar_checks", "recurrence_scaling_checks", "exact_grid_level_checks")) == 564
    assert independent["passed"] and not independent["findings"]
    assert independent["total_review_checks"] == 47
    notes = [ROOT / "paper" / ("ATTACK_" + name + "_2026_09_17.md") for name in
             ("FINITE_DATA", "OPTICAL_SEPARATORS", "OBSERVATION_SEPARATORS",
              "OBSERVATION_CONTRACTION", "GENERIC_SAMPLING", "CONTINUATION")]
    link_count = 0
    for note in notes + [ROOT / "paper/FINISH_LINE.md"]:
        for linked in re.findall(r'\]\(([^)]+)\)', note.read_text(encoding="utf-8")):
            if "://" not in linked and not linked.startswith("#"):
                assert (note.parent / linked.split("#")[0]).exists(), (note, linked)
                link_count += 1
    scripts = [ROOT / "experiments" / name for name in (
        "attack_finite_data_controls.py", "attack_optical_separators_control.py",
        "attack_observation_separators_control.py", "attack_observation_contraction_controls.py",
        "attack_observation_independent_review.py", "attack_continuation_audit.py")]
    for script in scripts:
        ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    canvas = CANVAS.read_text(encoding="utf-8")
    assert re.findall(r'id: "(T\d+)"', canvas) == [f"T{i}" for i in range(1, 11)]
    assert 'status: "Deferred until T1–T9"' in canvas
    assert 'from "cursor/canvas"' in canvas and canvas.count("import ") == 1
    for linked in re.findall(r'proof: "([^"]+)"', canvas):
        assert (ROOT / linked).is_file()
    assert not any(s in canvas for s in ("linear-gradient", "radial-gradient", "boxShadow", "fetch("))
    bound = notes + scripts + [ROOT / "paper/FINISH_LINE.md", ROOT / "HANDOFF.md", ROOT / "DIARY.md", CANVAS]
    result = dict(passed=True, source_binding_count=len(bindings), bindings=bindings,
                  reported_new_control_checks=950, separate_independent_review_checks=47,
                  reports_verified=len(reports), python_sources_parsed=len(scripts), local_links_verified=link_count,
                  canvas_target_and_source_checks_passed=True,
                  canvas_host_render_or_typescript_check_performed=False,
                  optical_evaluations=0, inverse_decisions=0, archive_observation_reads=0,
                  scope="Provenance, syntax and artifact consistency; not a new mathematical or optical performance test.",
                  artifact_hashes={str(p): sha(p) for p in bound})
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("bindings", "artifact_hashes")}))


if __name__ == "__main__":
    main()
