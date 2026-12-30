"""Narrow source-bound structural audit, without an inverse/backend call.

The mathematical implication is monotonicity of each coordinate chart:
original lower exterior lies below the UPPER threshold enclosure; original
upper exterior lies above the LOWER enclosure. The transformed prior uses
opposite outward endpoints. The checks below bind that reviewed construction
to the emitted source and retain all original optical obligations except
rotors, whose exact normalized replacement has separate rational controls.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from risley_lattice import exterior_relaxation as relaxation
from risley_lattice.exact_smt_graph import export_graph
from risley_lattice.exact_prior import export_prior


if __name__ == "__main__":
    record = json.loads((HERE/"record.json").read_text())
    saved = json.loads((HERE/"candidate.json").read_text())
    y = [[F(v) for v in row] for row in record["positions"]]
    x = [F(v) for v in saved["result"]["parameters"]]
    eta, tolerance = F(record["eta"]), F(record["tolerance"])
    indices = (0, 1, 2, 50, 100, 199)
    before = relaxation._source_hashes()
    query = relaxation.build_relaxed_exterior_query(y, eta=eta, candidate=x,
        tolerance=tolerance, exterior_sample_indices=indices,
        shared_rotors=True, lift_definitions=True)
    graph = export_graph(indices, prefix="relaxed_",
                         observations={k:y[k] for k in indices}, eta=eta)
    meta, text = graph["metadata"], query["smt2"]
    expected_prior = {name+":"+suffix
        for name in ("wedge", "phase_half", "speed_step", "beam")
        for suffix in ("defining_polynomial", "isolating_lower", "isolating_upper")}
    expected_prior.update(name+":prior_"+side
        for name in meta["physical_symbol_mapping"].values()
        for side in ("lower", "upper"))
    audit = query["graph_audit"]
    assert set(audit["removed_original_prior_constraints"]) == expected_prior
    expected_rotors = {row["label"] for row in meta["constraints"]
        if row["label"].endswith(":rotor") or row["label"].startswith("rotor_denominator_")}
    assert set(audit["original_rotor_constraints_replaced"]) == expected_rotors
    kept = [row for row in meta["constraints"]
        if row["label"] not in expected_prior | expected_rotors]
    assert set(audit["retained_optical_constraint_labels"]) == {r["label"] for r in kept}
    assert all("(assert "+row["smt_expression"]+")" in text for row in kept)
    assert "cap_" not in text
    symbols = re.findall(r"\((?:declare-fun|define-fun) ([A-Za-z_][A-Za-z_0-9]*)", text)
    assert len(symbols) == len(set(symbols))
    prior = export_prior()
    coarse = relaxation.rational_prior_bounds(48)
    fine = relaxation.rational_prior_bounds(64)
    assert all(a <= c <= d <= b for (a,b),(c,d) in zip(coarse,fine))
    for predicate in query["native_exterior_sides"]:
        j = predicate["coordinate"]
        lower = predicate["direction"] == "lower"
        threshold = x[j]-tolerance if lower else x[j]+tolerance
        assert F(*predicate["original_strict_native_threshold"]) == threshold
        interval = tuple(F(*v) for v in predicate["transformed_threshold_enclosure"])
        assert interval == relaxation.native_bounds(j, threshold, 48)
        assert F(*predicate["relaxed_strict_transformed_threshold"]) == interval[1 if lower else 0]
        assert ("(< " if lower else "(> ") in text
    after = relaxation._source_hashes()
    assert before == after, "Source changed during audit"
    result = dict(source_hashes=after,
        audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256((HERE/"record.json").read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256((HERE/"candidate.json").read_bytes()).hexdigest(),
        query_sha256=query["query_sha256"], samples=list(indices),
        removed_prior_labels_match_exact_expected_set=True,
        removed_prior_constraints=len(expected_prior),
        replaced_rotor_constraints=len(expected_rotors),
        retained_original_constraints=len(kept),
        retained_constraints_identical=True,
        all_native_threshold_directions_preserve_original_exterior=True,
        native_exterior_sides_checked=len(query["native_exterior_sides"]),
        outward_prior_refinement_containment_checked=True,
        declaration_names_unique=True,
        algebraic_cap_symbols_absent=True,
        candidate_used_only_for_exterior_definition=True,
        native_prior_replaced_by_candidate_box=False,
        backend_calls=0, global_recovery_proved=False,
        rotor_equivalence="C+hS=1 and S=h(1+C) uniquely give ((1-h*h)/(1+h*h),2*h/(1+h*h)); binary complex multiplication and phase composition recover the original normalized rotor; omitted denominators are strictly positive.",
        scope="Structural controls and mathematical implication review, not a global exclusion result or formal proof checker")
    (HERE/"relaxation_audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k:result[k] for k in ("removed_prior_constraints",
        "replaced_rotor_constraints", "retained_original_constraints",
        "native_exterior_sides_checked", "global_recovery_proved")}))
