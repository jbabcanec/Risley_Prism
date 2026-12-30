"""One saved fixture: exact rational interval compatibility, no inverse solve.

The float transform supplies arbitrary exact binary rational coordinates. All
subsequent proof arithmetic uses Fraction and integer isqrt, with outward
dyadic rounding after each primitive. No libm accuracy assumption is needed.
Run from the repository root; the parent process enforces a 60-second limit.
"""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'

from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.codex-deps'))
BITS = 80
SCALE = 1 << BITS
RESULTS = ROOT / 'experiments/results/algebraic_2026_09_16'
INPUT = RESULTS / 'projective_global_m10.json'
OUTPUT = RESULTS / 'projective_exact_witness.json'


def down(x):
    x = F(x)
    return F((x.numerator * SCALE) // x.denominator, SCALE)


def up(x):
    return -down(-F(x))


def rational(x):
    x = F(x)
    return {'numerator': str(x.numerator), 'denominator': str(x.denominator)}


@dataclass(frozen=True)
class Interval:
    lo: F
    hi: F

    def __post_init__(self):
        object.__setattr__(self, 'lo', F(self.lo))
        object.__setattr__(self, 'hi', F(self.hi))
        if self.lo > self.hi:
            raise ValueError('Reversed interval')

    @staticmethod
    def point(x):
        return Interval(F(x), F(x))

    @staticmethod
    def cast(x):
        return x if isinstance(x, Interval) else Interval.point(x)

    def __add__(self, other):
        other = self.cast(other)
        return Interval(down(self.lo + other.lo), up(self.hi + other.hi))

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -self.cast(other)

    def __mul__(self, other):
        other = self.cast(other)
        products = [a * b for a in (self.lo, self.hi)
                    for b in (other.lo, other.hi)]
        return Interval(down(min(products)), up(max(products)))

    __rmul__ = __mul__

    def square(self):
        lower = 0 if self.lo <= 0 <= self.hi else min(self.lo**2, self.hi**2)
        return Interval(down(lower), up(max(self.lo**2, self.hi**2)))

    def __truediv__(self, other):
        other = self.cast(other)
        if other.lo <= 0 <= other.hi:
            raise ValueError('Division interval contains zero')
        quotients = [a / b for a in (self.lo, self.hi)
                     for b in (other.lo, other.hi)]
        return Interval(down(min(quotients)), up(max(quotients)))

    def sqrt(self):
        if self.lo < 0:
            raise ValueError('Square-root interval contains negative values')
        lower = isqrt((self.lo.numerator * SCALE**2) // self.lo.denominator)
        upper = isqrt((self.hi.numerator * SCALE**2) // self.hi.denominator)
        if upper**2 * self.hi.denominator < self.hi.numerator * SCALE**2:
            upper += 1
        result = Interval(F(lower, SCALE), F(upper, SCALE))
        # Exact rational endpoint verification, independent of floating point.
        if not (result.lo >= 0 and result.lo**2 <= self.lo and
                self.hi <= result.hi**2):
            raise AssertionError('Invalid integer square-root enclosure')
        return result

    def export(self):
        return {'lower': rational(self.lo), 'upper': rational(self.hi)}


def polynomial(poly, values):
    total = Interval.point(0)
    for monomial, coefficient in poly.terms.items():
        term = Interval.point(coefficient)
        if len(monomial) == 2 and monomial[0] == monomial[1]:
            term = term * values[monomial[0]].square()
        else:
            for index in monomial:
                if values[index] is None:
                    raise AssertionError('Operation is not topologically ordered')
                term = term * values[index]
        total = total + term
    return total


def controls():
    exact = Interval.point(F(9, 16)).sqrt()
    assert exact.lo == exact.hi == F(3, 4)
    irrational = Interval.point(2).sqrt()
    assert irrational.lo**2 <= 2 <= irrational.hi**2
    assert irrational.hi - irrational.lo == F(1, SCALE)
    for item in (Interval(-1, -F(1, 2)), Interval(-1, 1)):
        try:
            item.sqrt()
        except ValueError:
            pass
        else:
            raise AssertionError('Negative sqrt control accepted')
    try:
        Interval.point(1) / Interval(-1, 1)
    except ValueError:
        pass
    else:
        raise AssertionError('Zero denominator control accepted')
    assert down(F(-1, 3)) <= F(-1, 3) <= up(F(-1, 3))
    assert (Interval(-2, 3).square()).lo == 0
    return {'rational_sqrt_exact': True, 'sqrt_two_squared_bounds': True,
            'negative_sqrt_controls_rejected': 2,
            'zero_denominator_rejected': True,
            'negative_rounding_outward': True, 'zero_crossing_square': True}


def run():
    started = time.monotonic()
    from risley_lattice.projective_graph import build_projective_graph, ProjectiveIntersection
    from risley_lattice.model import LO, HI

    checks = controls()
    saved = json.loads(INPUT.read_text(encoding='utf-8'))
    if saved['samples'] != 10 or saved['ideal_dt'] != [1, 20]:
        raise ValueError('Unexpected saved fixture sampling contract')
    eta = F(int(saved['eta']['numerator']), int(saved['eta']['denominator']))
    if eta != F(1, 1000000):
        raise ValueError('Unexpected saved noise allowance')
    theta = saved['truth_fixture_for_generation_only']
    graph = build_projective_graph(10)
    # This one float call only selects a rational point. Its accuracy is not
    # assumed: membership and compatibility of that exact point are proved below.
    seed = graph.witness_from_theta(theta)[:18]
    physical = [F.from_float(float(x)) for x in seed]
    inner = {**{i: F(21, 40) for i in range(3)},
             **{i: F(3, 10) for i in range(3, 6)},
             **{i: F(3, 20) for i in range(6, 9)},
             14: F(5, 12), 15: F(5, 12)}
    prior_records = []
    for i, value in enumerate(physical):
        if i in inner:
            passed = abs(value) <= inner[i]
            record = {'name': graph.physical_names[i], 'kind': 'angular_inner_box',
                      'absolute_inner_bound': rational(inner[i]), 'passed': passed}
        else:
            lo, hi = F.from_float(float(LO[i])), F.from_float(float(HI[i]))
            passed = lo <= value <= hi
            record = {'name': graph.physical_names[i], 'kind': 'original_binary64_prior',
                      'lower': rational(lo), 'upper': rational(hi), 'passed': passed}
        if not passed:
            raise AssertionError('Exact transformed point outside proven inner prior')
        record['exact_value'] = rational(value)
        prior_records.append(record)

    values = [None] * len(graph.variable_names)
    values[:18] = [Interval.point(x) for x in physical]
    indices = {name: i for i, name in enumerate(graph.variable_names)}
    crosses = []
    roots = []
    denominator_bounds = []
    for operation in graph.operations:
        if time.monotonic() - started > 55:
            raise TimeoutError('Cooperative 55-second safety limit')
        if isinstance(operation, ProjectiveIntersection):
            line = [polynomial(p, values) for p in operation.line]
            plane = [polynomial(p, values) for p in operation.plane]
            cross = [line[1]*plane[2] - line[2]*plane[1],
                     line[2]*plane[0] - line[0]*plane[2],
                     line[0]*plane[1] - line[1]*plane[0]]
            if cross[2].lo > 0:
                sign = 1
                nonzero_lower = cross[2].lo
            elif cross[2].hi < 0:
                sign = -1
                nonzero_lower = -cross[2].hi
            else:
                raise AssertionError('Intersection scale sign not resolved')
            norm = sum((v.square() for v in cross), Interval.point(0)).sqrt()
            if norm.lo <= 0:
                raise AssertionError('Intersection normalizer not strictly positive')
            prefix = graph.variable_names[operation.variables[0]][:-2]
            _, axis, sample, face = prefix.split('_')
            previous_scale = ('entry_s_' + axis if face == '0' else
                              f'ray_{axis}_{sample}_{int(face)-1}_s')
            old_scale = values[indices[previous_scale]]
            if old_scale.lo <= 0:
                raise AssertionError('Previous point is not finite positive-scale')
            propagation = cross[2] / old_scale
            for index, coordinate in zip(operation.variables, cross):
                values[index] = (sign * coordinate) / norm
            if values[operation.variables[2]].lo <= 0:
                raise AssertionError('Normalized point scale not strictly positive')
            crosses.append({'name': prefix, 'cross_scale': cross[2].export(),
                            'sign': sign, 'absolute_cross_scale_lower': rational(nonzero_lower),
                            'propagation_denominator': propagation.export(),
                            'positive_scale_lower': rational(values[operation.variables[2]].lo)})
            continue
        result = polynomial(operation.numerator, values)
        if operation.kind == 'sqrt':
            if result.lo <= 0:
                raise AssertionError('Physical root radicand not strictly positive')
            result = result.sqrt()
            roots.append({'name': graph.variable_names[operation.variable],
                          'positive_root_lower': rational(result.lo)})
        elif operation.kind == 'ratio':
            denominator = polynomial(operation.denominator, values)
            if denominator.lo <= 0 <= denominator.hi:
                raise AssertionError('Ratio denominator can vanish')
            denominator_bounds.append(denominator)
            result = result / denominator
        values[operation.variable] = result

    branch_records = []
    for constraint in graph.inequalities:
        enclosure = polynomial(constraint.polynomial, values)
        if enclosure.lo <= 0:
            raise AssertionError('Strict branch guard not proved: ' + constraint.label)
        branch_records.append({'label': constraint.label, 'strict_lower': rational(enclosure.lo)})
    # This is a consistency control, not a proof that an interval box is a root.
    equality_misses = [c.label for c in graph.equalities
                       if not (lambda v: v.lo <= 0 <= v.hi)(polynomial(c.polynomial, values))]
    if equality_misses:
        raise AssertionError('Algebraic-identity interval consistency failed')

    outputs = []
    max_error = F(0)
    for k in range(10):
        for axis in range(2):
            p, scale = values[graph.output_indices[k][axis]], values[graph.output_scale_indices[k][axis]]
            result = 256 * p / scale
            observation = F.from_float(float(saved['observations'][k][axis]))
            error = max(abs(result.lo-observation), abs(result.hi-observation))
            if error > eta:
                raise AssertionError('Saved observation not enclosed by certified allowance')
            max_error = max(max_error, error)
            outputs.append({'sample': k, 'axis': axis, 'observation_exact_binary64': rational(observation),
                            'enclosure': result.export(), 'absolute_error_upper': rational(error),
                            'within_eta': True})
    source_paths = [Path(__file__), ROOT/'risley_lattice/projective_graph.py',
                    ROOT/'risley_lattice/algebraic_graph.py', ROOT/'risley_lattice/model.py', INPUT]
    report = {'passed': True, 'fixture': 'fixed_regular', 'samples': 10,
              'seconds': time.monotonic()-started, 'hard_wall_seconds': 60,
              'dyadic_fraction_bits': BITS, 'ideal_dt': rational(F(1, 20)),
              'eta': rational(eta), 'exact_maximum_absolute_error_upper': rational(max_error),
              'maximum_error_decimal_for_display_only': float(max_error),
              'controls': checks, 'exact_transformed_parameters': prior_records,
              'angular_inner_box_proof': 'For x>=0, atan(x)<=x; pi>3. The bounds 21/40, 3/10, 3/20, 5/12 lie within tan(7*pi/40), tan(pi/10), tan(pi/20), tan(5*pi/36), respectively. Oddness covers negative values.',
              'strict_branch_guards_proved': len(branch_records),
              'branch_guards': branch_records, 'positive_roots': roots,
              'nonzero_ratio_denominators': len(denominator_bounds),
              'finite_nongrazing_intersections': crosses, 'outputs': outputs,
              'equality_interval_consistency_misses': equality_misses,
              'equality_consistency_is_not_a_root_test': True,
              'coefficient_and_source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
              'graph_structure_sha256': hashlib.sha256(json.dumps(graph.export_structure(),sort_keys=True,separators=(',',':')).encode()).hexdigest(),
              'compatibility_certified_for': 'Exact algebraic operation composition at the recorded exact transformed parameter point, ideal times k/20, and saved observations interpreted as exact binary64 rationals.',
              'native_theta_contract': 'The native theta was used only to select a transformed rational point. Exact native angles/speeds are the inverse-atan image of that point, not the original displayed theta.',
              'arithmetic_assumptions': 'Python exact integers, Fraction rational operations, integer isqrt and interpreter correctness; no floating-point/libm error assumption in the enclosure proof.',
              'limits': 'This is one forward compatibility witness. Complete graph/model equivalence and real trigonometric prior facts are mathematical arguments, not formalized by this script. It proves no inverse recovery, uniqueness, or population result.'}
    OUTPUT.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'seconds': report['seconds'], 'max_error_display': float(max_error),
                      'strict_guards': len(branch_records), 'intersections': len(crosses), 'output': str(OUTPUT)}))


if __name__ == '__main__':
    if '--worker' in sys.argv:
        run()
    else:
        options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'],
                                   cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding='utf-8', errors='replace', **options)
        try:
            stdout, stderr = process.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],
                               capture_output=True, **options)
            else:
                process.kill()
            process.communicate()
            raise SystemExit('Hard 60-second limit exceeded; no compatibility claim')
        print(stdout, end='')
        print(stderr, end='', file=sys.stderr)
        raise SystemExit(process.returncode)
