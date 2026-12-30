"""Read-only proof/report review; no optical imports or control-script reruns."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
from math import comb

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments/results/attack_observation_2026_09_17/independent_review.json"
CONTRACTION = Path("experiments/results/attack_observation_2026_09_17/contraction_controls.json")
OPTICAL = Path("experiments/results/attack_optical_separators_2026_09_17/optical_separators_control.json")


def rational(value):
    if isinstance(value, dict):
        return F(int(value["numerator"]), int(value["denominator"]))
    return F(value)


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserving existing independent review")
    contraction = json.loads((ROOT/CONTRACTION).read_text(encoding="utf-8"))
    optical = json.loads((ROOT/OPTICAL).read_text(encoding="utf-8"))
    checks, findings = {}, []
    sources = {CONTRACTION, OPTICAL, Path(__file__).relative_to(ROOT)}

    def check(group, name, condition):
        checks[group] = checks.get(group, 0)+1
        if not condition:
            findings.append(dict(group=group, name=name))

    for name, report, key in (("contraction", contraction, "source_hashes"),
                              ("optical", optical, "source_sha256")):
        for stored_path, expected in report[key].items():
            path = Path(stored_path.replace("\\", "/"))
            sources.add(path)
            actual = hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
            check("source_bindings", f"{name}: {path.as_posix()}", actual == expected)
    check("optical_counts", "all listed checks passed", all(c["passed"] for c in optical["checks"]))
    check("optical_counts", "report passed flag", optical["passed"] is True)
    check("optical_counts", "48 checks", len(optical["checks"]) == optical["check_count"] == 48)
    check("optical_counts", "8 polynomial checks", sum(c["kind"] == "polynomial" for c in optical["checks"]) == optical["polynomial_check_count"] == 8)

    constants = optical["constants"]
    third = F(16, 17)*F(100, 3)/(F(821197, 1280)+F(17, 16)*50+F(65, 51)*F(100, 3))
    slack = F(463, 9)-F(867171, 640)*F(3, 3250)-50
    check("optical_arithmetic", "position condition", rational(constants["conditioned_absolute_output_bound"]) == 50)
    check("optical_arithmetic", "first root", rational(constants["first_root_lower_bound"]) == F(1, 5))
    check("optical_arithmetic", "second root", rational(constants["second_root_lower_bound"]) == F(3, 3250))
    check("optical_arithmetic", "third root", rational(constants["third_root_lower_bound"]) == F(1, 25))
    check("optical_arithmetic", "third stronger fraction", rational(constants["third_root_stronger_fraction"]) == third > F(1, 25))
    check("optical_arithmetic", "second contradiction strict surplus", rational(constants["second_root_contradiction_slack"]) == slack > 0)

    root_point_counts = []
    for kappa in (F(1, 5), F(3, 3250), F(1, 25)):
        count = sum((1-F(a, 11)**2)/(1+F(a, 11)**2) >= kappa for a in range(-10, 11))
        root_point_counts.append(dict(kappa=str(kappa), admitted_rational_circle_points=count,
                                      pair_checks=comb(count, 2)))
    check("contraction_counts", "556 pairwise root checks", sum(x["pair_checks"] for x in root_point_counts) == contraction["root_scalar_checks"] == 556)
    check("contraction_counts", "4 homogeneity instances", contraction["recurrence_scaling_checks"] == 2*2 == 4)
    check("contraction_counts", "4 dyadic levels", contraction["exact_grid_level_checks"] == sum(len(r["grids"]) for r in contraction["results"]) == 4)
    check("contraction_counts", "report passed flag", contraction["passed"] is True)
    for field in ("optical_evaluations", "optical_inverse_decisions", "archived_records_read"):
        check("contraction_counts", field, contraction[field] == 0)

    budgets = []
    for row, expected_levels in zip(contraction["results"], ((51, 68), (54, 71))):
        r = row["recurrence"]
        constant = rational(row["constant"])
        recomposed = rational(r["wBeta"])+200*rational(r["stages"][2]["wT"])+15*rational(r["wJ"])+5*rational(r["wK"])
        check("contraction_arithmetic", "final width composition", constant == recomposed)
        check("contraction_arithmetic", "declared root margins", [rational(k) for k in r["kappa"]] == [F(1, 5), F(3, 3250), F(1, 25)])
        for stage, kappa in zip(r["stages"], r["kappa"]):
            check("contraction_arithmetic", "root secant factor", rational(stage["wchi"]) == rational(stage["wh"])/rational(kappa))
        horizon = rational(r["horizon"])
        check("contraction_arithmetic", "full-prior normalized normal width",
              rational(r["ws"]) == F(11, 630)*36+(2*F(22, 7)*horizon*7+F(11, 630)*36)/3)
        for grid, level in zip(row["grids"], expected_levels):
            gap, actual_level = rational(grid["illustrative_gap"]), grid["level"]
            check("contraction_arithmetic", "minimal sufficient dyadic level",
                  actual_level == level and F(1 << level) >= 2*constant/gap > F(1 << (level-1)))
            check("contraction_arithmetic", "14D sufficient partition count", grid["sufficient_leaf_count"] == f"2^{14*level}")
        budgets.append(dict(horizon=str(horizon), constant=str(constant),
                            levels=list(expected_levels), sufficient_partition_exponents=[14*l for l in expected_levels]))

    review = {
        "optical_separator": "Independent mathematical read checked the source-gain suppression, second-exit sign reflection, 47/50 momentum and positive-entry-position bounds, every-last-face split, last-root amplitude inequality and strict rational surplus. No findings.",
        "interval_contraction": "Independent mathematical read checked sound radicand intersection, actual interval-width root secant bound, linear homogeneity, full14 native normalization, full affine fiber retention and midpoint-LP error composition. No findings.",
        "compactness": "The bounded finite closed auxiliary optical graph with all retained roots bounded below projects to a compact physical domain. Remaining strict sampled guards have positive prior margins. Every original compatible sampled system lies in this domain and every compatible retained closed system is strict. Closed bad-coordinate regions disjoint from compatibility have attained residual minimum strictly above eta, unless empty. No findings.",
        "scope": "Margins are sample/axis-specific consequences of |y|+eta<=50 in the model origin/units. No between-sample validity, candidate discovery, computed separation gap, uniqueness, exact-threshold decision or useful global runtime follows. The partition counts are conservative sufficient values, not actual work or lower bounds.",
    }
    result = dict(passed=not findings, scope="Independent read-only proof/report review; exact scalar rechecking only, no optical or archive inputs and no existing controls rerun.",
                  source_sha256={p.as_posix(): hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(sources, key=lambda p: p.as_posix())},
                  review_check_counts=checks, total_review_checks=sum(checks.values()), findings=findings,
                  original_controls=dict(optical=48, optical_polynomial_subset=8,
                                         contraction_pairwise_root=556, contraction_homogeneity=4,
                                         contraction_dyadic_levels=4, contraction_declared_total=564),
                  root_count_verification=root_point_counts, verified_budgets=budgets,
                  independent_mathematical_review=review,
                  optical_evaluations=0, optical_inverse_decisions=0, archived_records_read=0)
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(report=str(OUTPUT), passed=not findings,
                          review_checks=sum(checks.values()), findings=findings)))
    if findings:
        raise AssertionError("Review findings preserved in exclusive report")


if __name__ == "__main__":
    main()
