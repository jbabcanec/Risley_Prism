"""Bounded exact/adversarial controls for poly_dual; no optical evaluations.

Two tiny two-variable LPs generate four numerical dual proposals. Exact vertex
enumeration checks the bounds independently of the verifier's derivation.
Additional fixed controls exercise rounding, malformed inputs, duplicate
sparse entries, signed equality multipliers, and residual corrections.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import threading
import time
from fractions import Fraction as F

START = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'experiments/results/algebraic_2026_09_16/poly_dual.json'
WATCHDOG = threading.Timer(60., lambda: os._exit(124))
WATCHDOG.daemon = True
WATCHDOG.start()
sys.path.insert(0, str(ROOT / '.codex-deps'))
# Load this stdlib-only module directly, avoiding package-level solver imports.
SPEC = importlib.util.spec_from_file_location('poly_dual_checked', ROOT / 'risley_lattice/poly_dual.py')
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)
from scipy.optimize import linprog
import scipy


def q(value):
    """Independent conversion for the small test's scalar values."""
    if isinstance(value, F): return value
    if isinstance(value, dict): return F(int(value['numerator']), int(value['denominator']))
    if isinstance(value, float): return F.from_float(value)
    return F(value)


def exact_vertices(eq_rows, eq_rhs, ub_rows, ub_rhs, bounds):
    """Enumerate all vertices of a bounded two-dimensional LP, exactly."""
    eq = [([q(row.get(j, 0)) for j in range(2)], q(rhs)) for row, rhs in zip(eq_rows, eq_rhs)]
    ub = [([q(row.get(j, 0)) for j in range(2)], q(rhs)) for row, rhs in zip(ub_rows, ub_rhs)]
    for j, (lower, upper) in enumerate(bounds):
        row = [F(0), F(0)]; row[j] = F(1)
        ub.append((row, q(upper)))
        ub.append(([-x for x in row], -q(lower)))
    vertices = set()
    for (a, b), (c, d) in itertools.combinations(eq + ub, 2):
        det = a[0]*c[1] - a[1]*c[0]
        if not det: continue
        x = ((b*c[1] - a[1]*d)/det, (a[0]*d - b*c[0])/det)
        if (all(sum(ai*xi for ai, xi in zip(a, x)) == b for a, b in eq)
                and all(sum(ai*xi for ai, xi in zip(a, x)) <= b for a, b in ub)):
            vertices.add(x)
    assert vertices
    return sorted(vertices)


def main():
    controls = []
    certificates = []

    def check(name, predicate, **details):
        assert predicate, name
        controls.append(dict(name=name, passed=True, **details))

    def reject(name, operation):
        try:
            operation()
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
            check(name, True, rejection=type(error).__name__)
        else:
            raise AssertionError(f'{name}: malformed input accepted')

    def retain(name, result):
        replay = MOD.replay_bound(json.loads(json.dumps(result['witness'], allow_nan=False)))
        check(name + '_serialization_replay', replay['exact_bound'] == result['exact_bound'])
        exact = q(result['exact_bound'])
        if result['bound'] is not None:
            display = q(result['bound'])
            check(name + '_directed_display', display <= exact if result['sense']=='lower' else display >= exact)
        certificates.append(dict(name=name, certificate=result))
        return exact

    fixtures = [
        dict(name='signed_equality_asymmetric_box', objective=[2, -1],
             eq_rows=[{0:1, 1:1}], eq_rhs=[1], ub_rows=[{0:-1}], ub_rhs=[F(-1,4)],
             bounds=[(-2,3),(-1,2)]),
        dict(name='rational_polygon', objective=[3,-5], eq_rows=[], eq_rhs=[],
             ub_rows=[{0:-1}, {1:-1}, {0:1,1:2}, {0:2,1:-1}],
             ub_rhs=[0,0,F(7,3),2], bounds=[(-1,3),(-2,4)])]
    for fixture in fixtures:
        problem = {key:value for key,value in fixture.items() if key!='name'}
        vertices = exact_vertices(problem['eq_rows'], problem['eq_rhs'], problem['ub_rows'], problem['ub_rhs'], problem['bounds'])
        values = [sum(q(c)*x for c,x in zip(problem['objective'], point)) for point in vertices]
        for sense in ('lower','upper'):
            sign = 1 if sense=='lower' else -1
            dense = lambda rows:[[float(q(row.get(j,0))) for j in range(2)] for row in rows]
            fit = linprog([sign*x for x in problem['objective']],
                          A_eq=dense(problem['eq_rows']) or None,
                          b_eq=list(map(float,problem['eq_rhs'])) or None,
                          A_ub=dense(problem['ub_rows']) or None,
                          b_ub=list(map(float,problem['ub_rhs'])) or None,
                          bounds=problem['bounds'], method='highs', options={'time_limit':3.})
            assert fit.success
            eq_mult = [sign*float(x) for x in fit.eqlin.marginals]
            ub_mult = [max(0.,-float(x)) for x in fit.ineqlin.marginals]
            name = fixture['name'] + '_' + sense
            result = MOD.verify_bound(**problem, eq_mult=eq_mult, ub_mult=ub_mult, sense=sense)
            bound = retain(name, result)
            true_extreme = min(values) if sense=='lower' else max(values)
            gap = true_extreme-bound if sense=='lower' else bound-true_extreme
            check(name + '_exact_vertex_extremum', 0 <= gap < F(1,10**12),
                  true_extreme=MOD.encode_rational(true_extreme), gap=MOD.encode_rational(gap))
            # Deliberately spoil every multiplier, while retaining mu>=0.
            eq_mult = [q(x)+F(11,37) for x in eq_mult]
            ub_mult = [q(x)+F(17,31) for x in ub_mult]
            bad = MOD.verify_bound(**problem, eq_mult=eq_mult, ub_mult=ub_mult, sense=sense)
            bound = retain(name + '_defective_duals', bad)
            check(name + '_defect_supported_over_box', bool(bad['residual']) and
                  (bound <= min(values) if sense=='lower' else bound >= max(values)))

    base = dict(objective={0:1}, eq_rows=[], eq_rhs=[], ub_rows=[], ub_rhs=[],
                bounds=[(-3,2)], eq_mult=[], ub_mult=[])
    lower = MOD.verify_bound(**base)
    upper = MOD.verify_bound(**base, sense='upper')
    check('no_constraints_box_bounds', q(lower['exact_bound'])==-3 and q(upper['exact_bound'])==2)
    duplicate = MOD.verify_bound([(0,F(1,3)),(0,F(2,3))], [], [], [], [], [(-3,2)], [], [])
    check('duplicate_sparse_columns_coalesced', duplicate['exact_bound']==lower['exact_bound'])
    zero = MOD.verify_bound({}, [{0:1},{0:2}], [1,2], [], [], [(1,1)], [-7,F(7,2)], [])
    retain('zero_objective_redundant_equalities_fixed_box', zero)
    check('redundant_equalities_cancel_exactly', q(zero['exact_bound'])==0 and not zero['residual'])
    check('float_is_not_intended_decimal', MOD.exact_rational(.1)!=F(1,10) and
          MOD.exact_rational('0.1')==F(1,10))
    fraction_bound = MOD.verify_bound(**(base | {'objective':[F(1,3)], 'bounds':[(1,1)]}))
    retain('fraction_rounding', fraction_bound)
    for sense in ('lower','upper'):
        tiny = MOD.verify_bound(**(base | {'objective':[F(1,2**1100)], 'bounds':[(1,1)]}), sense=sense)
        retain('subnormal_'+sense, tiny)
    huge = MOD.verify_bound(**(base | {'objective':[10**400], 'bounds':[(1,1)]}))
    retain('overflow_exact_only', huge)
    check('overflow_preserves_json_safe_exact_value', huge['bound'] is None and q(huge['exact_bound'])==10**400)
    # Near cancellation in a row and multiplier: no float dot product allowed.
    cancel = MOD.verify_bound({0:1}, [[(0,2**54),(0,1),(0,-2**54)]], [1], [], [], [(0,2)], [1], [])
    check('catastrophic_float_cancellation_control', q(cancel['exact_bound'])==1 and not cancel['residual'])
    reject('negative_inequality_multiplier', lambda: MOD.verify_bound(**(base | {'ub_rows':[{0:1}], 'ub_rhs':[2], 'ub_mult':[-1e-300]})))
    reject('nonfinite_coefficient', lambda: MOD.verify_bound(**(base | {'objective':[math.inf]})))
    reject('nan_multiplier', lambda: MOD.verify_bound(**(base | {'eq_rows':[{0:1}], 'eq_rhs':[1], 'eq_mult':[math.nan]})))
    reject('unbounded_coordinate', lambda: MOD.verify_bound(**(base | {'bounds':[(-math.inf,2)]})))
    reject('reversed_box', lambda: MOD.verify_bound(**(base | {'bounds':[(3,2)]})))
    reject('fractional_column_index', lambda: MOD.verify_bound(**(base | {'objective':{.5:1}})))
    reject('outside_column_index', lambda: MOD.verify_bound(**(base | {'objective':{1:1}})))
    reject('rhs_length_mismatch', lambda: MOD.verify_bound(**(base | {'ub_rows':[{0:1}]})))
    reject('malformed_rational_encoding', lambda: MOD.exact_rational({'numerator':1.5,'denominator':2}))
    reject('unknown_witness_version', lambda: MOD.replay_bound({'schema':'untrusted-version'}))
    payload = dict(complete=True, controls=controls, certificates=certificates,
                   tiny_lp_solves=4, optical_model_evaluations=0, inverse_or_population_runs=0,
                   hard_budget_seconds=60, lp_time_limit_seconds=3, blas_threads=1,
                   python=sys.version, scipy=scipy.__version__, elapsed_seconds=time.monotonic()-START,
                   source_hashes={str(path):hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
                                  for path in ('risley_lattice/poly_dual.py','experiments/poly_dual_check.py')},
                   scope='Exact bounds on supplied finite rational LPs only; no original polynomial feasible-set containment claim')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(controls_passed=len(controls), certificates=len(certificates),
                         elapsed_seconds=payload['elapsed_seconds'], output=str(OUTPUT))))


if __name__ == '__main__':
    try: main()
    finally: WATCHDOG.cancel()
