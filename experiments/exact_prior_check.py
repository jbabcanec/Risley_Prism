"""Tiny exact algebra controls for native-18 transformed prior endpoints.

Loads only exact_prior.py, bypassing package __init__ and its model imports.
Does not read archived cases or call any optical model or inverse solver.
"""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'risley_lattice/exact_prior.py'
OUTPUT = ROOT/'experiments/results/algebraic_2026_09_16/exact_prior_check.json'
spec = importlib.util.spec_from_file_location('standalone_exact_prior', SOURCE)
prior = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prior
spec.loader.exec_module(prior)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complex_power_real_coefficients(q):
    """Independent expansion by repeated multiplication by (1+i*t)."""
    real, imaginary = [1], [0]
    for _ in range(q):
        new_real, new_imaginary = [0]*(len(real)+1), [0]*(len(real)+1)
        for k in range(len(real)):
            new_real[k] += real[k]
            new_real[k+1] -= imaginary[k]
            new_imaginary[k] += imaginary[k]
            new_imaginary[k+1] += real[k]
        real, imaginary = new_real, new_imaginary
    while real and real[-1] == 0:
        real.pop()
    return tuple(real)


def run():
    started = time.monotonic(); checks = []

    def check(ok, name):
        checks.append(dict(check=name, passed=bool(ok)))

    def rejects(function, expected_exception, name):
        try:
            function()
        except expected_exception:
            check(True, name)
        else:
            check(False, name)

    check(prior.sturm_root_count((-1, 0, 1), F(-2), F(2)) == 2, 'sturm:two_distinct_roots')
    check(prior.sturm_root_count((-1, 0, 1), F(-2), F(0)) == 1, 'sturm:negative_root')
    check(prior.sturm_root_count((1, -2, 1), F(0), F(2)) == 1, 'sturm:repeated_root_counted_once')
    check(prior.sturm_root_count((1, 0, 1), F(-2), F(2)) == 0, 'sturm:no_real_roots')
    rejects(lambda: prior.sturm_root_count((-1, 0, 1), F(1), F(2)), ValueError, 'sturm:root_endpoint_rejected')
    rejects(lambda: prior.sturm_root_count((-1, 0, 1), 0.0, F(2)), TypeError, 'sturm:silent_float_rejected')
    caps = prior.validate_caps()
    for cap in prior.CAPS.values():
        check(cap.polynomial == complex_power_real_coefficients(cap.q), cap.name+':independent_complex_binomial_identity')
        check(all(value == 0 for value in cap.polynomial[1::2]), cap.name+':even_polynomial')
        check(prior.sturm_root_count(cap.polynomial, -cap.upper, -cap.lower) == 1, cap.name+':negative_endpoint_isolated')
    rejects(lambda: prior.AlgebraicCap('wrong_index', 20, 3, F(61, 100), F(62, 100)).validate(),
            AssertionError, 'caps:wrong_root_index_rejected')
    rejects(lambda: prior.AlgebraicCap('wide_interval', 20, 1, F(1, 100), F(62, 100)).validate(),
            AssertionError, 'caps:nonisolating_interval_rejected')
    for profile in ('original_binary64', 'exact_decimal'):
        rows = prior.transformed_prior(profile)
        check(len(rows) == 18 and [row.index for row in rows] == list(range(18)), profile+':all18_coordinates')
        check(tuple(row.native_name for row in rows) == prior.NATIVE_NAMES, profile+':native_name_mapping')
        check(tuple(row.transformed_name for row in rows) == prior.TRANSFORMED_NAMES, profile+':transformed_name_mapping')
        for row in rows:
            if row.upper.cap is not None:
                factor = F(1, 20) if row.index < 3 else F(1, 360) if 6 <= row.index < 9 else F(1, 180)
                check(row.upper.cap.angle_pi_fraction == row.native_upper*factor,
                      profile+':endpoint_chart_'+str(row.index))
                check(F(0) < row.upper.cap.angle_pi_fraction < F(1, 2), profile+':inside_tangent_chart_'+str(row.index))
        exported = prior.export_prior(profile)
        check(len(exported['coordinates']) == 18 and exported['exact_algebraic_root_representations'] is True,
              profile+':complete_serializable_export')
    check(prior.glass_bounds() == (F.from_float(1.3), F.from_float(1.8)), 'glass:default_original_literal_binary64')
    check(prior.glass_bounds('exact_decimal') == (F(13, 10), F(9, 5)), 'glass:exact_decimal_profile')
    check(all(original > decimal for original, decimal in zip(prior.glass_bounds(), prior.glass_bounds('exact_decimal'))),
          'glass:profiles_differ_by_positive_exact_amounts')
    rejects(lambda: prior.transformed_prior(dt=F(1, 19)), ValueError, 'grid:unsupported_exact_step_rejected')
    rejects(lambda: prior.transformed_prior(dt=0.05), TypeError, 'grid:silent_float_step_rejected')
    check(not any(name in sys.modules for name in ('risley_lattice', 'risley_lattice.model', 'risley_lattice.solve', 'core')),
          'execution:no_model_or_solver_import')
    return dict(passed=all(row['passed'] for row in checks), checks=checks,
                cap_validations=caps, default_prior=prior.export_prior(),
                exact_decimal_glass_bounds=[prior.rational_export(x) for x in prior.glass_bounds('exact_decimal')],
                binary64_minus_decimal_glass_bounds=[prior.rational_export(a-b) for a,b in
                                                     zip(prior.glass_bounds(), prior.glass_bounds('exact_decimal'))],
                source_hashes={'risley_lattice/exact_prior.py': digest(SOURCE),
                               'experiments/exact_prior_check.py': digest(Path(__file__))},
                seconds=time.monotonic()-started, optical_model_evaluations=0, inverse_solver_runs=0,
                archive_cases_read=0, floating_approximations_used=False,
                scope='Exact coordinate-prior representation and Sturm/control checks; no optical branch equivalence, inverse feasibility, or recovery claim')


if __name__ == '__main__':
    report = run()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('passed', 'seconds', 'optical_model_evaluations', 'inverse_solver_runs', 'archive_cases_read')}))
    raise SystemExit(0 if report['passed'] else 1)
