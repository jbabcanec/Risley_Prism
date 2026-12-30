"""Exact rational evaluation of a collective bound on saved observations.

Only stdlib arithmetic and JSON are used. No optical model is imported,
evaluated, or optimized. This preserves all earlier saved records.
"""
import importlib.util
import json
import hashlib
import time
from pathlib import Path
from fractions import Fraction as F

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'experiments/results/algebraic_2026_09_16/sparse_moment_ten_check.json'
OUTPUT = SOURCE.with_name('scan_excursion_bound.json')


def main():
    started = time.monotonic()
    module_path = ROOT/'risley_lattice/scan_excursion.py'
    spec = importlib.util.spec_from_file_location('exact_scan_excursion', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    saved = json.loads(SOURCE.read_text(encoding='utf-8'))
    observations = [[F(value) for value in row] for row in saved['observations']]
    result = module.certified_radius_on_grid(observations, F(1, 1000000))
    radius = result['radius']
    assert result['excluded'] and result['strict_exclusion_gap'] > 0
    next_radius = radius+F(1, result['grid_denominator'])
    next_result = module.exclude_small_wedges(observations, F(1, 1000000), next_radius)
    assert not next_result['excluded']
    native_degree_lower = F(1260, 22)*(radius-radius**3/3)
    assert native_degree_lower > F(4428239, 10000000)
    files = [Path(__file__), SOURCE, module_path, ROOT/'paper/SCAN_EXCURSION_BOUND.md']
    record = dict(completed=True, certificate=result,
                  native_degree_lower=native_degree_lower,
                  native_degree_conversion='atan(r)>=r-r^3/3, pi<22/7; wedge-angle prior is inside (-90,90) degrees',
                  next_grid_point=next_radius,
                  next_grid_point_strict_gap=next_result['strict_exclusion_gap'],
                  next_grid_point_interpretation='This analytic inequality does not exclude it; no feasibility claim',
                  observations_exact=observations,
                  observation_source='Exact binary64 rational values saved by the ten-sample diagnostic',
                  eta_source='Saved deterministic 1e-6 allowance; no statistical confidence interpretation',
                  compatible_exact_forward_witness='projective_exact_witness.json',
                  all_nuisance_parameters_retain_full_prior=True,
                  individual_parameter_bound=False,
                  physical_region_excluded='all three |tan(ax_i)| <= radius, with all other coordinates free in their full priors',
                  theorem_source='paper/SCAN_EXCURSION_BOUND.md',
                  mathematical_scope='Reduced exact model and original physical prior; model equivalence and stated eta are dependencies',
                  forward_model_evaluations=0, optimizer_runs=0,
                  exact_arithmetic_seconds=time.monotonic()-started,
                  source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in files})
    OUTPUT.write_text(json.dumps(record, indent=2, default=lambda x: str(x) if isinstance(x, F) else x), encoding='utf-8')
    print(json.dumps(dict(completed=True, radius=str(radius),
                          rigorous_native_degrees_lower=float(native_degree_lower),
                          exact_strict_gap=str(result['strict_exclusion_gap']),
                          gap_approx=float(result['strict_exclusion_gap']),
                          pairwise_excursion_upper_approx=float(result['envelope']['pairwise_excursion_upper']),
                          elapsed_seconds=record['exact_arithmetic_seconds'],
                          forward_model_evaluations=0, optimizer_runs=0)), flush=True)


if __name__ == '__main__':
    main()
