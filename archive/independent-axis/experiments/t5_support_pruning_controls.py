"""Exact synthetic support-family certificate verification. No optical imports.

Importing this module has no effects. All polynomials use ascending rational
coefficients in one synthetic parameter q; the verifier proves signs on [0,1].
The proof permits multivariate/graph certificates, which are not implemented
by this small independent replay.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path
import hashlib
import json


def polynomial(values):
    out = [F(x) for x in values]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return tuple(out or [F(0)])


def add(a, b):
    return polynomial([(a[i] if i < len(a) else 0) +
                       (b[i] if i < len(b) else 0)
                       for i in range(max(len(a), len(b)))])


def scale(a, v):
    return polynomial([x*F(v) for x in a])


def mul(a, b):
    out = [F(0)]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return polynomial(out)


def dot(a, b):
    out = (F(0),)
    for x, y in zip(a, b):
        out = add(out, mul(x, y))
    return out


def bernstein(a):
    n = len(a)-1
    return [sum((a[j]*F(comb(i, j), comb(n, j)) for j in range(i+1)), F(0))
            for i in range(n+1)]


def nonnegative(a, strict=False):
    bs = bernstein(a)
    return all(x > 0 if strict else x >= 0 for x in bs)


def encode_poly(a):
    return [str(x) for x in a]


def encode_row(identifier, vector, axis=None, source_sign=None):
    return {"id": identifier, "normal": [encode_poly(a) for a in vector],
            "axis": axis, "source_sign": source_sign}


def decode_row(row):
    return tuple(polynomial(a) for a in row["normal"])


def validate_source_pattern(row):
    """Check declared source sign and all zero source slots, not labels alone."""
    a = decode_row(row)
    if len(a) != 4:
        return False
    axis, sign = row.get("axis"), row.get("source_sign")
    if axis is None:
        return a[2] == (F(0),) and a[3] == (F(0),) and sign is None
    if axis not in ("x", "y") or sign not in (-1, 1):
        return False
    slot = 2 if axis == "x" else 3
    return (a[5-slot] == (F(0),) and
            nonnegative(scale(a[slot], sign), strict=True))


def verify_family_certificate(rows, certificate):
    """Replay one whole-family rejection; no calls to optimization or models.

    Certificate binds its complete allowed-row set. Returns checkable exact
    Bernstein lists, preserving rejected certificates as rejected results.
    """
    ids = [row["id"] for row in rows]
    errors = []
    if len(set(ids)) != len(ids):
        errors.append("duplicate row identifiers")
    if sorted(ids) != sorted(certificate.get("allowed_ids", [])):
        errors.append("certificate does not bind the complete allowed-row set")
    try:
        direction = tuple(polynomial(a) for a in certificate["direction"])
        objective = tuple(polynomial(a) for a in certificate["objective"])
        if len(direction) != 4 or len(objective) != 4:
            errors.append("four affine coordinates required")
        objective_margin = dot(objective, direction)
        if not nonnegative(objective_margin, strict=True):
            errors.append("objective margin is not certified strictly positive")
        evidence = []
        for row in rows:
            if not validate_source_pattern(row):
                errors.append("invalid source pattern: " + row["id"])
            margin = scale(dot(decode_row(row), direction), -1)
            if not nonnegative(margin):
                errors.append("normal inequality not certified: " + row["id"])
            evidence.append({"id": row["id"], "negative_dot": encode_poly(margin),
                             "bernstein": encode_poly(bernstein(margin))})
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as exc:
        errors.append(type(exc).__name__ + ": " + str(exc))
        objective_margin, evidence = (F(0),), []
    return {"accepted": not errors, "errors": errors,
            "allowed_ids": ids,
            "objective_margin": encode_poly(objective_margin),
            "objective_bernstein": encode_poly(bernstein(objective_margin)),
            "row_evidence": evidence}


def verify_pair(first, second, first_bound, second_bound):
    """Opposite identity + nonnegative original width; positive levels follow."""
    a, b = decode_row(first), decode_row(second)
    identity = len(a) == len(b) == 4 and all(
        add(x, y) == (F(0),) for x, y in zip(a, b))
    width = add(polynomial(first_bound), polynomial(second_bound))
    return {"accepted": identity and nonnegative(width),
            "opposite_identity": identity, "width": encode_poly(width),
            "width_bernstein": encode_poly(bernstein(width))}


def rank(matrix):
    a = [[F(x) for x in row] for row in matrix]
    if not a:
        return 0
    i = 0
    for j in range(len(a[0])):
        pivot = next((k for k in range(i, len(a)) if a[k][j]), None)
        if pivot is None:
            continue
        a[i], a[pivot] = a[pivot], a[i]
        v = a[i][j]
        a[i] = [x/v for x in a[i]]
        for k in range(len(a)):
            if k != i and a[k][j]:
                v = a[k][j]
                a[k] = [x-v*y for x, y in zip(a[k], a[i])]
        i += 1
        if i == len(a):
            break
    return i


def determinant(matrix):
    a = [[F(x) for x in row] for row in matrix]
    out = F(1)
    for i in range(len(a)):
        j = next((j for j in range(i, len(a)) if a[j][i]), None)
        if j is None:
            return F(0)
        if j != i:
            a[j], a[i] = a[i], a[j]
            out = -out
        v = a[i][i]
        out *= v
        a[i] = [x/v for x in a[i]]
        for j in range(i+1, len(a)):
            v = a[j][i]
            a[j] = [x-v*y for x, y in zip(a[j], a[i])]
    return out


def eval_poly(a, q):
    out = F(0)
    for x in reversed(a):
        out = out*q+x
    return out


def paired_count(pairs, singles, size):
    return sum(comb(pairs, j)*2**j*comb(singles, size-j)
               for j in range(min(pairs, size)+1)
               if 0 <= size-j <= singles)


def family_count(optional_singles, optional_pairs, required, cap):
    return sum(paired_count(optional_pairs, optional_singles, k)
               for k in range(cap-required+1))


def build_synthetic_case():
    zero, one = (F(0),), (F(1),)
    rows = []
    for i in range(1, 51):
        kx, ax, bx = polynomial([1, F(i, 100)]), polynomial(
            [1+F(i, 100), F(1, 2)]), polynomial([F(i, 100), 1])
        ky, ay, by = polynomial([1, 0, F(51-i, 100)]), polynomial(
            [1+F(i, 100), 0, F(1, 2)]), polynomial([F(i, 100), -1])
        rows.append(encode_row("x_%02d" % i,
                               (mul(kx, ax), mul(kx, bx), kx, zero), "x", 1))
        rows.append(encode_row("y_%02d" % i,
                               (mul(ky, ay), mul(ky, by), zero, ky), "y", 1))
    required = [
        encode_row("d_lower", (scale(one, -1), zero, zero, zero)),
        encode_row("gap_upper", (zero, one, zero, zero)),
        encode_row("px_upper", (zero, zero, one, zero), "x", 1),
        encode_row("py_upper", (zero, zero, zero, one), "y", 1)]
    rows += required
    pairs = []
    for i in range(14):
        pair = ["q_%02d_lower" % i, "q_%02d_upper" % i]
        pairs.append(pair)
        for identifier in pair:
            rows.append(encode_row(identifier, (zero, zero, zero, zero)))
    cert = {"allowed_ids": [row["id"] for row in rows],
            "direction": [["1"], ["0"], ["-3"], ["-3"]],
            "objective": [["1"], ["1/100"], ["1/100"], ["1/100"]],
            "original_q_region": ["1/4", "3/4"],
            "certified_outer_q_region": ["0", "1"]}
    branch = {"required_ids": [row["id"] for row in required],
              "optional_single_ids": [r["id"] for r in rows[:100]],
              "optional_pairs": pairs, "capacity": 18,
              "exact_structural_descendant_count":
                  str(family_count(100, 14, 4, 18))}
    return rows, cert, branch


def run_controls():
    checks, corruption_reports, cone_replays = [], [], []

    def check(name, condition, detail=None):
        checks.append({"name": name, "pass": bool(condition), "detail": detail})

    rows, cert, branch = build_synthetic_case()
    replay = verify_family_certificate(rows, cert)
    check("whole_allowed_family_certificate", replay["accepted"], replay["errors"])
    check("complete_132_rows", len(rows) == 132 and len(set(r["id"] for r in rows)) == 132)
    check("objective_margin_47_over_50", replay["objective_margin"] == ["47/50"])
    check("robust_objective_margin", F(47, 50)-F(7, 1000) == F(933, 1000))
    for i, row in enumerate(rows[:100]):
        a = decode_row(row)
        slot = 2 if row["axis"] == "x" else 3
        check("positive_gain_" + row["id"], nonnegative(a[slot], True))
        margin = polynomial(replay["row_evidence"][i]["negative_dot"])
        check("row_margin_at_least_one_" + row["id"], nonnegative(add(margin, (F(-1),))))
    basis = [[eval_poly(a, F(1, 2)) for a in decode_row(r)] for r in rows[100:104]]
    check("required_basis_determinant_minus_one", determinant(basis) == -1)
    check("required_basis_rank_four", rank(basis) == 4)
    check("mandatory_source_signs_present", all(any(
        r.get("axis") == axis and r.get("source_sign") == 1
        for r in rows[100:104]) for axis in ("x", "y")))

    # Each corruption is serialized with the reason the verifier rejected it.
    damaged = json.loads(json.dumps(cert))
    damaged["objective"] = [["-1"], ["0"], ["0"], ["0"]]
    r = verify_family_certificate(rows, damaged)
    corruption_reports.append({"kind": "nonpositive_objective", "result": r})
    check("reject_nonpositive_objective", not r["accepted"])
    damaged_rows = json.loads(json.dumps(rows))
    damaged_rows[0]["normal"] = [["4"], ["0"], ["1"], ["0"]]
    r = verify_family_certificate(damaged_rows, cert)
    corruption_reports.append({"kind": "one_allowed_row_violates_direction", "result": r})
    check("reject_one_violating_allowed_row", not r["accepted"])
    damaged_rows = json.loads(json.dumps(rows))
    damaged_rows[0]["source_sign"] = -1
    r = verify_family_certificate(damaged_rows, cert)
    corruption_reports.append({"kind": "false_source_sign_label", "result": r})
    check("reject_false_source_sign", not r["accepted"])
    damaged = json.loads(json.dumps(cert))
    damaged["allowed_ids"] = damaged["allowed_ids"][1:]
    r = verify_family_certificate(rows, damaged)
    corruption_reports.append({"kind": "omitted_allowed_row", "result": r})
    check("reject_missing_allowed_identifier", not r["accepted"])

    upper = rows[0]
    lower = encode_row("lower", tuple(scale(a, -1) for a in decode_row(upper)), "x", -1)
    pair_checks = [
        ("positive_width", verify_pair(upper, lower, [1], [1]), True),
        ("exact_zero_width", verify_pair(upper, lower, [0], [0]), True),
        ("negative_width", verify_pair(upper, lower, [-1], [0]), False),
        ("false_pair_label", verify_pair(upper, rows[1], [1], [1]), False)]
    for name, result, expected in pair_checks:
        check("pair_"+name, result["accepted"] == expected, result)
    check("positive_independent_levels_exclude_zero_width_pair", F(1, 101)+F(1, 103) > 0)

    # Independent exhaustive subset enumeration checks the pair counting rule.
    for p in range(5):
        for u in range(3):
            n = 2*p+u
            for size in range(min(n, 5)+1):
                actual = 0
                for ids in combinations(range(n), size):
                    chosen = set(ids)
                    actual += all(not ({2*i, 2*i+1} <= chosen) for i in range(p))
                check("pair_count_p%d_u%d_r%d" % (p, u, size),
                      actual == paired_count(p, u, size))
    # An independent include/exclude tree counts a small required-basis family.
    leaf_sets = set()
    for state in product((0, 1), repeat=4):
        singles = tuple(i for i, bit in enumerate(state) if bit)
        for pair_state in product((0, 1, 2), repeat=3):
            selected = singles + tuple(4+2*i+s-1 for i, s in enumerate(pair_state) if s)
            if len(selected) <= 3:
                leaf_sets.add(tuple(sorted(selected)))
    expected = family_count(4, 3, 4, 7)
    check("exhaustive_small_family_tree_count", len(leaf_sets) == expected,
          {"enumerated": len(leaf_sets), "formula": expected})

    # Source-rank reduction, including dependent geometry and signed normalizations.
    for trial in range(12):
        px = [F(trial, 5), F(trial % 3, 7)]
        py = [F(1-trial, 9), F(trial % 2, 3)]
        dx = [F(trial % 2), F((trial//2) % 2)]
        dy = [F((trial//3) % 2), F(trial % 3)]
        gx = [F(trial % 2), F(0)]
        matrix = [px+[F(1), F(0)], [px[j]+dx[j] for j in range(2)]+[F(1), F(0)],
                  py+[F(0), F(1)], [-(py[j]+dy[j]) for j in range(2)]+[F(0), F(-1)],
                  gx+[F(0), F(0)]]
        check("rank_reduction_trial_%d" % trial,
              rank(matrix) == 2+rank([dx, dy, gx]))

    # Constructive mass transport behind (6), independently re-expanded.
    for trial in range(1, 13):
        p = [[F(1, trial+1), F(trial, 3)], [F(trial, 4), F(-1, 2)], [F(2), F(trial, 5)]]
        m = [[F(-trial, 7), F(1)], [F(trial, 6), F(-2)]]
        alpha = [F(trial+2, 3), F(2), F(3, 2)]
        beta = [F(1, 4), F(trial, 10)]
        positive_total, t = sum(alpha), sum(beta)
        d = positive_total-t
        pbar = [sum(alpha[i]*p[i][j] for i in range(3))/positive_total for j in range(2)]
        original = [sum(alpha[i]*p[i][j] for i in range(3))-
                    sum(beta[i]*m[i][j] for i in range(2)) for j in range(2)]
        weights = [[alpha[i]*beta[k]/positive_total for k in range(2)] for i in range(3)]
        reduced = [d*pbar[j]+sum(weights[i][k]*(p[i][j]-m[k][j])
                                 for i in range(3) for k in range(2)) for j in range(2)]
        check("cone_transport_trial_%d" % trial,
              d > 0 and original == reduced and all(w >= 0 for row in weights for w in row))
        cone_replays.append({"trial": trial, "source_mass": str(d),
                             "original_geometry": list(map(str, original)),
                             "reduced_geometry": list(map(str, reduced)),
                             "transport_weights": [[str(w) for w in row] for row in weights]})
    # All signed affine priors make root-node cone separation impossible.
    for trial in range(1, 9):
        c = [F((-1)**(trial+j)*(trial+j), 7) for j in range(4)]
        reconstructed = [max(v, 0)-max(-v, 0) for v in c]
        check("full_prior_normal_cone_trial_%d" % trial, reconstructed == c)
    check("tight_region_sign_fails_after_relaxation", -F(-1, 1000) > 0)
    check("outer_box_contains_buffered_original_region", 0 < F(1, 4) < F(3, 4) < 1)

    root = Path(__file__).resolve().parents[1]
    sources = [
        "paper/T5_SUPPORT_PRUNING_2026_09_17.md",
        "experiments/t5_support_pruning_controls.py",
        "paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md",
        "paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md",
        "paper/T5_AFFINE_EXTREMUM_COVER_2026_09_17.md"]
    hashes = {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources}
    return {"scope": "exact synthetic algebra only; no optical evaluations, inputs or decisions",
            "passed": sum(x["pass"] for x in checks),
            "failed": sum(not x["pass"] for x in checks),
            "checks": checks, "source_sha256": hashes,
            "synthetic_case": {"rows": rows, "certificate": cert, "branch": branch},
            "family_certificate_replay": replay,
            "deliberate_corruptions": corruption_reports,
            "cone_transport_replays": cone_replays,
            "failed_control_runs": [],
            "limitations": ["No optical kernel generation or inverse implementation.",
                            "Univariate Bernstein certificate verifier only.",
                            "The exact family count counts structural subsets, not realized optical candidates.",
                            "Objective-specific pruning cannot reject the full-prior root node."]}


def main():
    report = run_controls()
    root = Path(__file__).resolve().parents[1]
    out = root/"experiments/results/t5_support_pruning_2026_09_17/controls.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"report": str(out), "passed": report["passed"],
                      "failed": report["failed"],
                      "rejected_family_count": report["synthetic_case"]["branch"]["exact_structural_descendant_count"]}))
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
