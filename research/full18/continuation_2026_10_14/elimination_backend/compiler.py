"""Exact full-prior coupled-vector decision formulas with retained rotor lifts.

The formula is an existential graph of the complete sampled inverse.  A SAT
answer is one witness, UNSAT excludes the queried set, and UNKNOWN excludes
nothing.  This is not an enumeration or quantifier-free description of the
whole compatible set.  Every graph auxiliary has the physical meaning and
positive-branch guard given in reduced_algebraic_inverse_addendum.md.

Only this module's load_record reads observations.  It accepts their original
exact decimal strings and error allowance; no generating parameters, local
neighborhood, fitted seed, or preconditioner is an input.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[4]
Z3_DIRECTORY = ROOT / '.codex-deps' / 'z3_exact'
if str(Z3_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(Z3_DIRECTORY))
import z3

if not Path(z3.__file__).resolve().is_relative_to(Z3_DIRECTORY.resolve()):
    raise ImportError('Expected the isolated .codex-deps/z3_exact installation')


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_prior = _load_file('_coupled_exact_prior', ROOT / 'risley_lattice/exact_prior.py')
_rotor = _load_file('_coupled_rotor_lift', ROOT / 'research/full18/continuation_2026_10_13/analytic_rotor_lift/rotor_lift.py')


def rational(value):
    """Exact Z3 rational; binary floating input is deliberately rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise TypeError('An exact int, string, or Fraction is required')
    value = Fraction(value)
    return z3.RealVal(f'{value.numerator}/{value.denominator}')


def polynomial(coefficients, variable):
    result = z3.RealVal(0)
    for coefficient in reversed(coefficients):
        result = result * variable + rational(coefficient)
    return result


def exact_solver(timeout_ms=10000, memory_mb=768, reorder=True):
    """NLSAT elimination without the solve-eqs substitution preprocessing.

    Low-degree optical graph variables and shared giant-rotation coordinates
    remain in the submitted polynomial system.  NLSAT may choose its own
    projection ordering, but it may not approximate zero or inline variables.
    """
    if type(timeout_ms) is not int or timeout_ms < 1:
        raise ValueError('timeout_ms must be a positive integer')
    if type(memory_mb) is not int or memory_mb < 1:
        raise ValueError('memory_mb must be a positive integer')
    if type(reorder) is not bool:
        raise TypeError('reorder must be Boolean')
    tactic = z3.Then(
        z3.Tactic('simplify'),
        z3.Tactic('tseitin-cnf'),
        z3.With(z3.Tactic('nlsat'), zero_accuracy=0, inline_vars=False,
                randomize=False, shuffle_vars=False, reorder=reorder, seed=0,
                max_memory=memory_mb),
    )
    solver = tactic.solver()
    solver.set(timeout=timeout_ms)
    return solver


@lru_cache(maxsize=1)
def algebraic_caps():
    """Exact algebraic endpoints; isolating intervals never replace bounds."""
    result = {}
    metadata = {}
    for name, cap in _prior.CAPS.items():
        details = cap.validate()  # exact Sturm root count and positive index
        variable = z3.Real('endpoint_' + name)
        solver = exact_solver(timeout_ms=10000)
        solver.add(polynomial(cap.polynomial, variable) == 0,
                   variable > rational(cap.lower), variable < rational(cap.upper))
        answer = solver.check()
        if answer != z3.sat:
            raise RuntimeError(f'Exact endpoint construction failed: {name}: {answer}')
        endpoint = solver.model().eval(variable, model_completion=True)
        if not z3.is_algebraic_value(endpoint):
            raise AssertionError('Expected a non-rational algebraic endpoint')
        result[name] = endpoint
        metadata[name] = dict(details, exact_z3_root=endpoint.sexpr())
    return result, metadata


@dataclass(frozen=True)
class Sample:
    k: int
    x: Fraction
    y: Fraction


@dataclass(frozen=True)
class Record:
    samples: tuple[Sample, ...]
    epsilon: Fraction
    input_sha256: str
    path: str

    @property
    def sample_count(self):
        return len(self.samples)


def load_record(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    data = json.loads(raw)
    # These mandatory strings are the authoritative exact observation input.
    error = data['observation_error_per_coordinate_exact']
    if not isinstance(error, str):
        raise TypeError('Measurement allowance must be an exact string')
    epsilon = Fraction(error)
    if epsilon < 0:
        raise ValueError('Negative measurement allowance')
    samples = []
    for item in data['samples']:
        if type(item['sample']) is not int or item['sample'] < 0:
            raise ValueError('Expected a nonnegative integer sample index')
        k = item['sample']
        if not all(isinstance(item[name], str) for name in ('time_exact', 'x', 'y')):
            raise TypeError('Times and positions must be authoritative exact strings')
        if Fraction(item['time_exact']) != Fraction(k, 20):
            raise ValueError('This rotor compiler requires exact time k/20')
        samples.append(Sample(k, Fraction(item['x']), Fraction(item['y'])))
    if not samples or len({sample.k for sample in samples}) != len(samples):
        raise ValueError('Need nonempty unique sample indices')
    return Record(tuple(samples), epsilon, hashlib.sha256(raw).hexdigest(), str(path))


@dataclass
class CompiledProblem:
    constraints: list[Any]
    variables: dict[str, Any]
    metadata: dict[str, Any]
    sample_outputs: dict[int, tuple[Any, Any]]

    @property
    def physical(self):
        return {name: self.variables[name] for name in self.metadata['variable_groups']['shared_physical']}

    def ordered_constraints(self, ordering='default'):
        """Preserve the exact constraint multiset while staging giant bounds.

        giant_first puts all three giant coordinates before any speed occurs
        in the submitted assertion sequence.  Alongside reorder=False, this
        requests that shared giant variables remain low in the arithmetic
        ordering, so sample variables can be projected first.  The public Z3
        API does not expose the final NLSAT internal variable map; this is a
        reproducible encounter-order strategy, not a claim to have inspected
        or forced every subsequent internal elimination choice.
        """
        if ordering not in ('default', 'giant_first'):
            raise ValueError('ordering must be default or giant_first')
        if ordering == 'default':
            return list(self.constraints)
        indices = self.metadata['giant_bound_constraint_indices']
        selected = set(indices)
        result = ([self.constraints[i] for i in indices]
                  + [c for i, c in enumerate(self.constraints) if i not in selected])
        if sorted(c.get_id() for c in result) != sorted(c.get_id() for c in self.constraints):
            raise AssertionError('Ordering changed the constraint multiset')
        return result

    def solver(self, timeout_ms=10000, memory_mb=768, ordering='default'):
        ordered = self.ordered_constraints(ordering)
        reorder = ordering == 'default'
        solver = exact_solver(timeout_ms, memory_mb, reorder=reorder)
        solver.add(*ordered)
        self.metadata['last_solver_ordering'] = {
            'requested': ordering,
            'nlsat_reorder': reorder,
            'nlsat_shuffle_vars': False,
            'nlsat_inline_vars': False,
            'constraint_multiset_preserved': True,
            'leading_giant_bound_count': (len(self.metadata['giant_bound_constraint_indices'])
                                          if ordering == 'giant_first' else 0),
            'final_internal_variable_map_verified': False,
            'reason': 'The public Z3 API does not expose the NLSAT variable map.',
        }
        return solver

    def query_constraints(self, name='feasibility'):
        """No narrowed default query: complete-prior feasibility is [] only.

        Native parameter range queries may be expressed with threshold(),
        preserving the full prior and every compatible branch on that side.
        """
        if name != 'feasibility':
            raise ValueError('Use threshold() for an explicit exact range query')
        return []

    def threshold(self, native_name, relation, bound):
        """Exact rational thresholds for geometry and positive glass indices.

        Angular threshold conversion is deliberately not silently rounded.
        All eighteen coordinates still occur in the base compatible formula.
        """
        if isinstance(bound, bool) or not isinstance(bound, (int, str, Fraction)):
            raise TypeError('Threshold must be an exact int, string, or Fraction')
        bound = Fraction(bound)
        v = self.variables
        if native_name in ('source_x', 'source_y', 'gap', 'distance'):
            lhs, rhs = v[native_name], rational(bound)
        elif native_name in ('n1', 'n2', 'n3'):
            if bound < 0:
                raise ValueError('Glass thresholds must be nonnegative')
            q = 1 + v['beam_x']**2 + v['beam_y']**2
            lhs = (v['index_h']**2 + q - 1 if native_name == 'n1'
                   else q + v['index_c' + native_name[-1]])
            rhs = rational(bound * bound) * q
        else:
            raise ValueError('Supported native query coordinates: source_x/y,gap,distance,n1/2/3')
        comparisons = {'<': lambda: lhs < rhs, '<=': lambda: lhs <= rhs,
                       '>': lambda: lhs > rhs, '>=': lambda: lhs >= rhs,
                       '=': lambda: lhs == rhs}
        if relation not in comparisons:
            raise ValueError('Unsupported threshold relation')
        return comparisons[relation]()


def build_problem(record, variant='direct', sample_indices=None, radix=None):
    """Compile exact physical feasibility over the unchanged full native prior.

    sample_indices is exclusively a benchmark diagnostic selector: omitted
    means every supplied observation, while a subset is labelled as such.
    The same original record-wide radix is used for a subset, so benchmarks
    do not disguise late/high-power samples by renumbering them.
    """
    start = time.perf_counter()
    if variant not in ('direct', 'lifted'):
        raise ValueError('variant must be direct or lifted')
    if not isinstance(record, Record):
        raise TypeError('Use load_record to obtain an exact Record')
    caps, cap_metadata = algebraic_caps()
    by_k = {sample.k: sample for sample in record.samples}
    selected = tuple(by_k) if sample_indices is None else tuple(sample_indices)
    if not selected or len(set(selected)) != len(selected) or any(k not in by_k for k in selected):
        raise ValueError('Sample selector must contain distinct supplied indices')
    full_count = max(by_k) + 1
    plan = (_rotor.choose_radix(full_count) if radix is None
            else _rotor.RotorPlan(full_count, radix))
    variables = {}
    constraints = []
    groups = {'shared_physical': [], 'shared_rotor_lift': [], 'sample_auxiliary': [], 'chart_bool': []}

    def real(name, group='sample_auxiliary'):
        if name in variables:
            raise ValueError('Duplicate variable ' + name)
        value = z3.Real(name)
        variables[name] = value
        groups[group].append(name)
        return value

    def bound(value, lower, upper):
        constraints.extend((value >= lower, value <= upper))

    def define(name, expression):
        value = real(name)
        constraints.append(value == expression)
        return value

    # This is a bijective chart of the eighteen physical coordinates; indices
    # use h,c2,c3 exactly as in the five-root compiler, not fixed glass values.
    speeds = [real('speed_' + str(j), 'shared_physical') for j in range(1, 4)]
    wedges = [real('wedge_' + str(j), 'shared_physical') for j in range(1, 4)]
    phases = [real('phase_' + str(j), 'shared_physical') for j in range(1, 4)]
    h = real('index_h', 'shared_physical')
    c2 = real('index_c2', 'shared_physical')
    c3 = real('index_c3', 'shared_physical')
    tx = real('beam_x', 'shared_physical')
    ty = real('beam_y', 'shared_physical')
    bx = real('source_x', 'shared_physical')
    by = real('source_y', 'shared_physical')
    gap = real('gap', 'shared_physical')
    distance = real('distance', 'shared_physical')
    for values, cap_name in ((speeds, 'speed_step'), (wedges, 'wedge'),
                             (phases, 'phase_half'), ([tx, ty], 'beam')):
        for value in values:
            bound(value, -caps[cap_name], caps[cap_name])
    bound(bx, -5, 5)
    bound(by, -5, 5)
    bound(gap, 2, 15)
    bound(distance, 50, 200)
    t2 = tx * tx + ty * ty
    Q = 1 + t2
    nlo2, nhi2 = rational(Fraction(169, 100)), rational(Fraction(81, 25))
    constraints.extend((h > 0, h*h >= nlo2 * Q - t2, h*h <= nhi2 * Q - t2))
    for c in (c2, c3):
        bound(c, (nlo2 - 1) * Q, (nhi2 - 1) * Q)
    glass_coordinates = (h*h - 1, c2, c3)
    counts = {'prior': len(constraints), 'shared_rotor': 0, 'sample_rotor': 0,
              'optical_and_traversal': 0, 'observation': 0}

    ws, charts = [], []
    giant_bound_indices = []
    if variant == 'lifted':
        ac, bc = _rotor.half_power_polynomials(plan.radix)
        for j, speed in enumerate(speeds, 1):
            w = real('giant_' + str(j), 'shared_rotor_lift')
            positive = z3.Bool('positive_chart_' + str(j))
            variables[str(positive)] = positive
            groups['chart_bool'].append(str(positive))
            ws.append(w)
            charts.append(positive)
            giant_bound_indices.extend((len(constraints), len(constraints)+1))
            bound(w, -1, 1)
            A, B = polynomial(ac, speed), polynomial(bc, speed)
            constraints.extend((z3.Implies(positive, A*w - B == 0),
                                z3.Implies(z3.Not(positive), B*w + A == 0)))
    counts['shared_rotor'] = len(constraints)-counts['prior']

    sample_outputs = {}
    for k in selected:
        sample = by_k[k]
        tilts = []
        count_start = len(constraints)
        for j, (v, r, f) in enumerate(zip(speeds, wedges, phases)):
            ux, uy = real(f'k{k}_p{j+1}_ux'), real(f'k{k}_p{j+1}_uy')
            if variant == 'direct':
                numerator = _rotor.multiply((1-f*f, 2*f), _rotor.power((1-v*v, 2*v), k))
                numerator = tuple(r * x for x in numerator)
                denominator = (1+f*f) * (1+v*v)**k
                constraints.extend((denominator*ux == numerator[0], denominator*uy == numerator[1]))
            else:
                numerator, denominator = plan.tilt_fraction(r, f, v, ws[j], 1, k)
                q, _ = plan.digits(k)
                for u, n in zip((ux, uy), numerator):
                    if q % 2:
                        constraints.extend((z3.Implies(charts[j], denominator*u == n),
                                            z3.Implies(z3.Not(charts[j]), denominator*u == -n)))
                    else:
                        constraints.append(denominator*u == n)
            tilts.append((ux, uy))
        counts['sample_rotor'] += len(constraints)-count_start
        count_start = len(constraints)

        X = (tx, ty)
        Z, L = z3.RealVal(1), z3.RealVal(1)
        p = (bx + 6*tx, by + 6*ty)
        for j, (u, c, ell) in enumerate(zip(tilts, glass_coordinates, (gap, gap, distance)), 1):
            prefix = f'k{k}_p{j}_'
            D = define(prefix+'D', 1 + u[0]*u[0] + u[1]*u[1])
            L2 = define(prefix+'Lprev2', L*L)
            if j == 1:
                H = h
            else:
                H = real(prefix+'H')
                constraints.extend((H*H == Z*Z + c*L2, H > 0))
            ux = define(prefix+'dot_u_X', u[0]*X[0] + u[1]*X[1])
            up = define(prefix+'dot_u_p', u[0]*p[0] + u[1]*p[1])
            P = define(prefix+'P', H - ux)
            E = real(prefix+'E')
            constraints.extend((P > 0, E*E == P*P - D*c*L2, E > 0))
            Zn = define(prefix+'Z', H*D-P+E)
            Xn = (define(prefix+'X', X[0]*D+u[0]*(P-E)),
                  define(prefix+'Y', X[1]*D+u[1]*(P-E)))
            Ln = define(prefix+'L', L*D)
            constraints.append(Zn > 0)
            # First strict inequality requires reaching the tilted exit after
            # its entrance.  S/P is its positive distance to the next plane.
            constraints.append(3+up > 0)
            S = define(prefix+'remaining_distance_numerator', ell*P-H*up-3*ux)
            constraints.append(S > 0)
            pe = (real(prefix+'exit_x'), real(prefix+'exit_y'))
            pn = (real(prefix+'next_x'), real(prefix+'next_y'))
            ZP = define(prefix+'ZP', Zn*P)
            for axis in range(2):
                constraints.extend((P*(pe[axis]-p[axis]) == X[axis]*(3+up),
                                    ZP*(pn[axis]-pe[axis]) == S*Xn[axis]))
            X, Z, L, p = Xn, Zn, Ln, pn
        counts['optical_and_traversal'] += len(constraints)-count_start
        count_start = len(constraints)
        sample_outputs[k] = p
        eps = rational(record.epsilon)
        for value, measured in zip(p, (sample.x, sample.y)):
            bound(value, rational(measured)-eps, rational(measured)+eps)
        counts['observation'] += len(constraints)-count_start

    metadata = {
        'model': 'exact coupled vector Snell, three ordered two-interface prisms',
        'variant': variant,
        'record_path': record.path,
        'record_sha256': record.input_sha256,
        'epsilon_exact': str(record.epsilon),
        'record_samples': record.sample_count,
        'selected_samples': list(selected),
        'complete_record': set(selected) == set(by_k),
        'sample_subset_is_only_a_diagnostic': set(selected) != set(by_k),
        'full_native_prior_unchanged': True,
        'native_prior': {'speeds_hz': ['-7/2','7/2'], 'wedge_degrees': [-18,18],
                         'phase_degrees': [-18,18], 'glass_indices': ['13/10','9/5'],
                         'beam_degrees': [-25,25], 'source_coordinates': [-5,5],
                         'gap': [2,15], 'distance': [50,200]},
        'algebraic_endpoints': cap_metadata,
        'radix': plan.radix if variant == 'lifted' else None,
        'rotor_plan_bounds': plan.bounds(),
        'chart_combinations_retained': 8 if variant == 'lifted' else 1,
        'shared_physical_real_variables': len(groups['shared_physical']),
        'shared_rotor_real_variables': len(groups['shared_rotor_lift']),
        'sample_auxiliary_real_variables': len(groups['sample_auxiliary']),
        'boolean_chart_variables': len(groups['chart_bool']),
        'real_variables': len(variables)-len(groups['chart_bool']),
        'assertions': len(constraints),
        'constraint_counts': counts,
        'variable_groups': groups,
        'giant_bound_constraint_indices': giant_bound_indices,
        'optical_square_roots_per_sample': 5,
        'physical_checks': ['positive roots','forward incidence','forward axial exit',
                            'strict internal traversal','strict next-plane traversal'],
        'zero_wedges_colliding_signed_speeds_retained': True,
        'solver_pipeline': 'simplify -> tseitin-cnf -> nlsat; no solve-eqs',
        'solver_exactness': {'zero_accuracy': 0, 'inline_vars': False,
                            'randomize': False, 'shuffle_vars': False, 'seed': 0},
        'status_semantics': {'sat': 'one exact witness; not all compatible solutions enumerated',
                             'unsat': 'queried set empty; trusted solver, no independent proof',
                             'unknown': 'no exclusion or range reduction'},
        'build_seconds': time.perf_counter()-start,
    }
    return CompiledProblem(constraints, variables, metadata, sample_outputs)


def ast_metrics(problem):
    """DAG size and maximum input polynomial degree (before solver lowering)."""
    visited = set()
    degrees = {}

    def visit(node):
        identity = node.get_id()
        if identity in visited:
            return degrees.get(identity, 0)
        visited.add(identity)
        if z3.is_rational_value(node) or z3.is_algebraic_value(node):
            degree = 0
        elif z3.is_const(node) and node.sort().kind() == z3.Z3_REAL_SORT:
            degree = 1
        else:
            ds = [visit(child) for child in node.children()]
            kind = node.decl().kind()
            if kind == z3.Z3_OP_MUL:
                degree = sum(ds)
            elif kind == z3.Z3_OP_POWER:
                exponent = node.arg(1)
                degree = ds[0] * exponent.as_long()
            else:
                degree = max(ds, default=0)
        degrees[identity] = degree
        return degree

    maximum = max(visit(c) for c in problem.constraints)
    return {'input_ast_dag_nodes': len(visited), 'maximum_input_polynomial_degree': maximum}
