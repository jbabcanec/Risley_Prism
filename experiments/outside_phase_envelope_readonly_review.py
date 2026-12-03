"""Independent read-only review of retained phase-envelope applicability.

No optical or envelope module is imported. No envelope is recalculated.
Only stored records, exact rational thresholds and source text are checked.
"""

import ast
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/results/outside_2026_09_17"
AUDIT = BASE / "phase_envelope_archive_audit.json"
CONTROL = BASE / "phase_envelopes_scalar_controls.json"
INPUT = ROOT / "experiments/results/lisa_2026_09_10/classification_all/cases.jsonl"
MODEL = ROOT / "risley_lattice/model.py"
OUTPUT = BASE / "phase_envelope_readonly_review.json"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pair(value):
    return [value.numerator, value.denominator]


def literal(node):
    """Evaluate only arithmetic/list literals, never execute source code."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.List):
        return [literal(item) for item in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -literal(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left) + literal(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return literal(node.left) * literal(node.right)
    raise ValueError(f"Unexpected nonliteral prior expression: {ast.dump(node)}")


def original_prior():
    values = {}
    for node in ast.parse(MODEL.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("LO", "HI"):
                    assert isinstance(node.value, ast.Call)
                    assert isinstance(node.value.func, ast.Attribute)
                    assert isinstance(node.value.func.value, ast.Name)
                    assert node.value.func.value.id == "np" and node.value.func.attr == "array"
                    values[target.id] = [Q(value) for value in literal(node.value.args[0])]
    assert len(values["LO"]) == len(values["HI"]) == 18
    return values["LO"], values["HI"]


def independent_pi_bracket():
    """Machin plus exact alternating-series partial sums; no module import."""
    brackets = []
    for denominator in (5, 239):
        terms = [Q((-1) ** k, (2 * k + 1) * denominator ** (2 * k + 1)) for k in range(13)]
        even_partial = sum(terms[:12], Q(0))
        next_partial = even_partial + terms[12]
        assert even_partial < next_partial
        brackets.append((even_partial, next_partial))
    a, b = brackets
    lower, upper = 16 * a[0] - 4 * b[1], 16 * a[1] - 4 * b[0]
    assert 3 < lower < upper < Q(22, 7)
    return lower, upper


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Preserve existing review: {OUTPUT}")
    start = time.perf_counter()
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    control = json.loads(CONTROL.read_text(encoding="utf-8"))
    findings = []
    checks = Counter()

    def check(condition, name, context=None):
        checks[name] += 1
        if not condition:
            findings.append({"check": name, "context": context})
        return bool(condition)

    check(audit["passed"] and audit["failure"] is None, "applicability_report_completed")
    check(control["passed"] and control["exact_scalar_checks"] == 100, "frozen_scalar_controls_passed")
    bindings = []
    for report_name, report in (("applicability", audit), ("frozen_controls", control)):
        for path, expected in report["source_hashes"].items():
            actual = sha(ROOT / path)
            bindings.append({"report": report_name, "path": path, "expected": expected, "actual": actual})
            check(actual == expected, "source_hash_binding", {"report": report_name, "path": path})
    check(sha(CONTROL) == audit["frozen_control_report_sha256"], "frozen_report_hash_binding")
    check(control["source_sha256"] == sha(ROOT / "experiments/outside_phase_envelopes.py"), "control_source_hash_alias")
    check(control["proof_sha256"] == sha(ROOT / "paper/OUTSIDE_PHASE_ENVELOPES_2026_09_17.md"), "control_proof_hash_alias")

    lo, hi = original_prior()
    pi_lo, pi_hi = independent_pi_bracket()
    eta, step = Q(*audit["eta"]), Q(*audit["phase_change_degrees"])
    check(eta == Q(1, 100000) and step == Q(3, 1000), "declared_threshold_contract")
    check(Q(*audit["native_phase_error_floor"]) == step / 2, "declared_error_floor")
    check(step / 2 > Q(1, 1000) and step / 2 > Q(0.001), "floor_exceeds_both_native_tolerance_conventions")
    factor = (pi_hi / 180) ** 2 * step

    selected = {}
    for item in audit["selected"]:
        key = (item["seed0"], item["case"])
        check(key not in selected, "selected_key_unique", list(key))
        selected[key] = item
    check(len(selected) == len(audit["selected"]) == audit["ideal_specifications_covered"] == 444, "selected_count_exact")
    total = admissible = old_overlap = 0
    seen = set()
    reviewed = []
    missing = set(selected)
    input_digest = hashlib.sha256()
    for line_number, raw in enumerate(INPUT.open("rb"), 1):
        input_digest.update(raw)
        if not raw.strip():
            continue
        row = json.loads(raw)
        key = (row["seed0"], row["case"])
        check(key not in seen, "saved_key_unique", list(key))
        seen.add(key)
        total += 1
        is_admissible = row["physical"]["status"] == "certified_admissible"
        admissible += is_admissible
        if key not in selected:
            continue
        missing.discard(key)
        item = selected[key]
        context = {"seed0": key[0], "case": key[1], "source_line": line_number}
        check(item["source_line"] == line_number, "selected_source_line_matches", context)
        check(is_admissible, "selected_saved_physical_status", context)
        truth = [Q(value) for value in row["truth"]]
        check(len(truth) == 18, "selected_full18_shape", context)
        violations = [j for j, value in enumerate(truth) if not lo[j] <= value <= hi[j]]
        check(not violations, "selected_full18_original_prior", dict(context, violating_coordinates=violations))
        for j, value in enumerate(truth):
            check(lo[j] <= value <= hi[j], "selected_native_coordinate_prior", dict(context, coordinate=j))
        caps = [abs(value) for value in truth[3:6]]
        beam_cap = max(abs(truth[14]), abs(truth[15]))
        check([Q(*value) for value in item["wedge_caps_degrees"]] == caps, "exact_binary64_wedge_caps_match", context)
        check(Q(*item["beam_cap_degrees"]) == beam_cap, "exact_binary64_beam_cap_matches", context)
        constants = [Q(*value) for value in item["response_constants"]]
        check(len(constants) == 3 and all(value > 0 and (1 << 64) % value.denominator == 0 for value in constants), "stored_response_constants_positive_dyadic", context)
        calculated = [constant * factor * cap for constant, cap in zip(constants, caps)]
        recorded = [Q(*value) for value in item["phase_output_bounds"]]
        check(recorded == calculated, "stored_thresholds_match_independent_exact_arithmetic", context)
        qualifiers = [j for j, value in enumerate(calculated) if value <= eta]
        check(qualifiers == item["qualifying_prisms_zero_based"] and bool(qualifiers), "qualifying_prisms_exact", context)
        old = row["accuracy_by_noise"]["1e-05"]["native_impossible"]
        check(old == item["earlier_saved_eta_1e_5_obstruction"], "saved_noise_flag_overlap_matches", context)
        old_overlap += bool(old)
        phase_witnesses = []
        for j in qualifiers:
            coordinate = 6 + j
            before = truth[coordinate]
            after = before - step if before >= 0 else before + step
            alternative = list(truth)
            alternative[coordinate] = after
            check(all(lo[k] <= value <= hi[k] for k, value in enumerate(alternative)), "inward_phase_alternative_full18_prior", dict(context, prism=j))
            check(abs(after - before) == step, "exact_phase_separation", dict(context, prism=j))
            check((before >= 0 and after < before) or (before < 0 and after > before), "phase_change_direction_toward_interior", dict(context, prism=j))
            tolerance = Q(row["native_tolerance"][coordinate])
            check(step / 2 > tolerance, "floor_exceeds_saved_native_tolerance", dict(context, prism=j))
            phase_witnesses.append({
                "prism_zero_based": j, "native_coordinate": coordinate,
                "original_phase_exact": pair(before), "alternative_phase_exact": pair(after),
                "output_bound_exact": pair(calculated[j]), "allowance_slack_exact": pair(eta - calculated[j]),
                "native_error_floor_exact": pair(step / 2), "saved_native_tolerance_exact": pair(tolerance),
            })
        reviewed.append(dict(context, full18_prior_containment=not violations,
                             qualifying_prisms_zero_based=qualifiers,
                             previous_saved_obstruction=bool(old), phase_witnesses=phase_witnesses))

    check(not missing, "all_selected_records_found", sorted(missing))
    check(total == audit["total_saved_failures"] == audit["saved_records_read"] == 18402, "saved_record_total_exact")
    check(admissible == audit["saved_admissible_specifications"] == audit["scalar_envelope_computations"] == 15759, "saved_admissible_total_exact")
    check(old_overlap == audit["previous_saved_obstruction_overlap"] == 443, "old_noise_overlap_total_exact")
    check(audit["certified_all_time_envelopes"] + audit["uncertified_envelopes"] == admissible, "envelope_aggregate_partition_consistent")
    check(sum(audit["refusal_reasons"].values()) == audit["uncertified_envelopes"], "envelope_refusal_aggregate_consistent")
    check(input_digest.hexdigest() == audit["source_hashes"][INPUT.relative_to(ROOT).as_posix()], "streamed_input_hash_matches")
    for key in ("new_archive_observation_classifications", "noiseless_recoveries", "optical_scan_evaluations", "optical_inverse_decisions", "regenerated_truths"):
        check(audit[key] == 0, "zero_optical_or_original_observation_claim", key)

    report = {
        "passed": not findings,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "review_source_sha256": sha(Path(__file__).resolve()),
        "reviewed_applicability_report_sha256": sha(AUDIT),
        "original_prior_source_sha256": sha(MODEL),
        "frozen_scalar_control_report_sha256": sha(CONTROL),
        "source_hash_bindings": bindings,
        "saved_records_read": total,
        "saved_admissible_count_independently_recounted": admissible,
        "selected_rows_independently_reviewed": len(reviewed),
        "selected_rows_in_original_full18_prior": sum(item["full18_prior_containment"] for item in reviewed),
        "qualifying_phase_witnesses_checked": sum(len(item["phase_witnesses"]) for item in reviewed),
        "previous_saved_noise_obstruction_overlap_independently_recounted": old_overlap,
        "selected_without_previous_noise_flag": [{"seed0": item["seed0"], "case": item["case"]} for item in reviewed if not item["previous_saved_obstruction"]],
        "independently_reconstructed_pi_bracket": {"lower": pair(pi_lo), "upper": pair(pi_hi), "method": "Machin identity; 12-term and 13-term exact rational alternating atan sums"},
        "original_prior_exact_binary64": {"LO": [pair(value) for value in lo], "HI": [pair(value) for value in hi]},
        "check_counts": dict(checks),
        "findings": findings,
        "reviewed_rows": reviewed,
        "unrecomputed_quantities": {
            "all_time_envelope_count_reported": audit["certified_all_time_envelopes"],
            "uncertified_envelope_count_reported": audit["uncertified_envelopes"],
            "response_constants": "Stored M values are positive dyadics and provenance-bound to frozen source; their recurrence was not rerun.",
            "envelope_count_status": "Aggregate consistency and source provenance checked; individual nonselected envelope results are not retained in this audit and were not independently recomputed.",
        },
        "optical_evaluations": 0, "optical_inverse_decisions": 0,
        "scalar_envelope_recomputations": 0, "truth_regenerations": 0,
        "new_original_observation_classifications": 0,
        "elapsed_seconds": time.perf_counter() - start,
        "scope": "Selected saved specifications and their ideal mathematical outputs only. Exact inward phase alternatives remain in the original full18 prior. No simulator or original observation discrepancy is certified.",
    }
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("passed", "selected_rows_independently_reviewed", "selected_rows_in_original_full18_prior", "qualifying_phase_witnesses_checked", "previous_saved_noise_obstruction_overlap_independently_recounted", "findings")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
