"""Observation-only exact feasibility and ambiguity queries for all18.

Both ambiguity copies range over the original independent-axis native prior
and fit every supplied observation at the same hard error allowance. Native
separation is strictly greater than twice the requested accuracy in at least
one coordinate. No candidate, calibrated coordinate, or local box is used.

Pair UNSAT proves compatible-set coordinate diameters at most 2*tolerance.
Together with feasibility this proves existence of an accurate bounding-box
midpoint, not accuracy or physical compatibility of an arbitrary candidate.
This module builds queries only; it invokes no solver or numerical model.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import re

from . import recoverability_recurrence as optical
from . import exact_native_accuracy as native


MODEL = 'independent_axis'
GRID = 'ideal_k_over_20'
SCHEMA = 'observation_only_full18_recoverability_query.v1'
_DECLARATION = re.compile(r'^\(declare-fun ([A-Za-z_][A-Za-z_0-9]*) \(\) Real\)$')
_DEFINITION = re.compile(r'^\(define-fun ([A-Za-z_][A-Za-z_0-9]*) \(\) Real ')


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError('Exact int/Fraction required; explicitly convert stored binary64 observations')
    return F(value)


def _pair(value):
    return [value.numerator, value.denominator]


def _plain(value):
    if isinstance(value, F):
        return _pair(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _inputs(observations, eta, sample_indices, grid, tolerance=None):
    if grid != GRID:
        raise ValueError('Only the exact ideal_k_over_20 clock is supported')
    try:
        y = tuple(tuple(_q(v) for v in row) for row in observations)
    except TypeError as exc:
        raise TypeError('Observations must be rows of two exact int/Fraction values') from exc
    if not y or any(len(row) != 2 for row in y):
        raise ValueError('A nonempty two-coordinate observation record is required')
    indices = tuple(range(len(y))) if sample_indices is None else tuple(sample_indices)
    if (len(indices) != len(y) or any(type(k) is not int or k < 0 for k in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('One distinct nonnegative integer sample index per observation is required')
    allowance = _q(eta)
    if allowance < 0:
        raise ValueError('The hard observation error allowance must be nonnegative')
    tolerances = None
    if tolerance is not None:
        if isinstance(tolerance, (int, F)) and not isinstance(tolerance, bool):
            tolerances = (_q(tolerance),)*18
        else:
            try:
                tolerances = tuple(_q(v) for v in tolerance)
            except TypeError as exc:
                raise TypeError('Tolerance must be exact int/Fraction or an exact 18-vector') from exc
        if len(tolerances) != 18 or any(v <= 0 for v in tolerances):
            raise ValueError('Every one of the eighteen native tolerances must be positive')
    binding = dict(model=MODEL, grid=GRID, exact_dt=[1, 20],
                   original_prior_profile='original_binary64', all_supplied_observations_used=True,
                   observations=[[k, [_pair(v) for v in row]] for k, row in zip(indices, y)],
                   eta=_pair(allowance))
    if tolerances is not None:
        binding['native_tolerances'] = list(map(_pair, tolerances))
    return dict(y=y, indices=indices, record=dict(zip(indices, y)), eta=allowance,
                tolerance=tolerances, binding=binding)


def _assemble(graphs, accuracy=None):
    """Merge only declared shared prior constants; instance symbols stay disjoint."""
    declarations, definitions, assertions = [], [], []
    declared, defined, roles = {}, set(), {}
    prior = graphs[0]['metadata']['coordinate_prior']
    for graph in graphs:
        metadata = graph['metadata']
        if metadata['coordinate_prior'] != prior:
            raise ValueError('Optical copies have different native priors')
        if metadata['observations_are_symbolic'] or metadata['allowance_is_symbolic']:
            raise ValueError('An actual record and a fixed common allowance are required')
        for line in graph['declarations']:
            match = _DECLARATION.fullmatch(line)
            if match is None:
                raise ValueError('Unexpected optical declaration format')
            name = match[1]
            role = metadata['declarations'][name]
            if name in declared:
                if (role != 'shared_algebraic_prior_constant' or roles[name] != role
                        or declared[name] != line):
                    raise ValueError('Unexpected collision between optical copies')
                continue
            declared[name] = line; roles[name] = role; declarations.append(line)
        for line in graph['definitions']:
            match = _DEFINITION.match(line)
            if match is None or match[1] in defined or match[1] in declared:
                raise ValueError('Repeated or malformed optical definition')
            defined.add(match[1]); definitions.append(line)
        assertions.extend(graph['assertions'])
    if accuracy is not None:
        for name in accuracy['declarations']:
            if name in declared or name in defined:
                raise ValueError('Native accuracy constant collided with an optical symbol')
            line = f'(declare-fun {name} () Real)'
            declared[name] = line; roles[name] = 'shared_native_accuracy_constant_or_auxiliary'
            declarations.append(line)
        assertions.extend(f'(assert {condition})' for condition in accuracy['assertions'])
        # These are two exchangeable explanations of the same record. Every
        # separated unordered pair has a representative in this closed order;
        # all equal-speed pairs remain. This exchanges whole systems only,
        # never the physically significant order of prisms within a system.
        left, right = [g['metadata']['physical_symbol_mapping'] for g in graphs]
        assertions.append(f'(assert (<= {left["h1"]} {right["h1"]}))')
        assertions.append(f'(assert (not {accuracy["expression"]}))')
    # The bounded exact backend owns solver options/check-sat/model commands.
    text = '\n'.join(['(set-logic QF_NRA)']+declarations+definitions+assertions)+'\n'
    return text, dict(declared_reals=len(declared), optical_definitions=len(defined),
                      assertions=len(assertions), declaration_roles=roles)


def _separator_relation(relation, separator, bits):
    """Safe rational cuts of the exact tangent thresholds, never point guesses.

    With 0 <= L < t < U, delta^2 > U^2*p^2 implies the exact separation,
    and exact separation implies delta^2 > L^2*p^2. Here p=1+x*z; the
    original angular charts justify the native comparison and keep p>0.
    The squared polynomial inclusions themselves only require p^2>=0.
    Identity coordinates and full-prior-width tautologies remain exact.
    """
    if separator == 'exact':
        return dict(relation, separator=separator, rational_thresholds=[])
    scale = 1 << bits
    replacements, thresholds = {}, []
    for constant in relation['constants']:
        descriptor = constant['descriptor']
        lower, upper = descriptor['isolating_interval']
        dyadic_lower = F((lower*scale).__floor__(), scale)
        dyadic_upper = F((upper*scale).__ceil__(), scale)
        if not 0 <= dyadic_lower <= lower < upper <= dyadic_upper:
            raise ArithmeticError('Rational tangent enclosure failed')
        threshold = dyadic_lower if separator == 'outer' else dyadic_upper
        replacements[constant['symbol']] = native.rational(threshold)
        thresholds.append(dict(angle_pi_fraction=descriptor['angle_pi_fraction'],
            exact_tangent_isolator=descriptor, dyadic_bits=bits,
            lower=dyadic_lower, upper=dyadic_upper, encoded_threshold=threshold,
            encoded_endpoint='lower' if separator == 'outer' else 'upper',
            lower_strictly_below_exact_tangent=True, upper_strictly_above_exact_tangent=True))

    def substitute(expression):
        for name, value in replacements.items():
            expression = re.sub(r'\b'+re.escape(name)+r'\b', lambda _: value, expression)
        return expression

    return dict(relation, expression=substitute(relation['expression']),
        declarations=[], assertions=[], constants=[], separator=separator,
        coordinates=[dict(row, comparison=substitute(row['comparison'])) for row in relation['coordinates']],
        rational_thresholds=thresholds)


def _result(context, graphs, accuracy, kind):
    text, statistics = _assemble(graphs, accuracy)
    mappings = [g['metadata']['physical_symbol_mapping'] for g in graphs]
    names = [v for g in graphs for v in g['physical_variables']]
    if len(names) != 18*len(graphs) or len(set(names)) != len(names):
        raise ValueError('Every optical instance must contain eighteen distinct unknowns')
    sources = {}
    for graph in graphs:
        for name, value in graph['metadata']['source_hashes'].items():
            if name in sources and sources[name] != value:
                raise ValueError('Conflicting optical source bindings')
            sources[name] = value
    directory = Path(__file__).resolve().parent
    for name in ('recoverability_query.py', 'recoverability_graph.py', 'exact_native_accuracy.py'):
        sources['risley_lattice/'+name] = hashlib.sha256((directory/name).read_bytes()).hexdigest()
    binding = dict(context['binding'], query_kind=kind)
    records = []
    for graph in graphs:
        records.append(dict(prefix=graph['metadata']['instance_prefix'],
            construction=graph.get('construction_metadata'),
            sample_indices=graph['metadata']['sample_indices'],
            physical_symbol_mapping=graph['metadata']['physical_symbol_mapping'],
            observations=[dict(index=r['index'], axes=[dict(axis=a['axis'], output_symbol=a['output_symbol'],
                observation_expression=a['observation_expression']) for a in r['axes']])
                for r in graph['metadata']['records']],
            constraint_labels=[r['label'] for r in graph['metadata']['constraints']],
            statistics=graph['metadata']['statistics']))
    metadata = dict(schema=SCHEMA, query_kind=kind, model=MODEL, grid=GRID,
        exact_dt=[1, 20], all_supplied_samples_used_in_every_copy=True,
        sample_indices=list(context['indices']), sample_count=len(context['indices']),
        optical_copies=len(graphs), physical_unknowns=len(names), unknowns_per_copy=18,
        both_copies_use_full_original_prior=len(graphs) == 2,
        full_original_prior=True, prior=graphs[0]['metadata']['coordinate_prior'],
        calibrated_coordinates=[], candidate_input_used=False, local_box_used=False,
        sample_subsetting_used=False, same_exact_record_and_eta_in_every_copy=True,
        shared_prior_constant_count=sum(v == 'shared_algebraic_prior_constant'
                                        for v in statistics['declaration_roles'].values()),
        optical_copies_metadata=records, statistics=statistics,
        backend_invocations=0, inverse_solver_calls=0, optical_model_evaluations=0,
        archive_records_read=0, exact_polynomial_encoding=True)
    if accuracy is not None:
        separator = accuracy['separator']
        metadata.update(native_tolerances_exact=list(map(_pair, context['tolerance'])),
            pair_copy_exchange_ordered=True, pair_copy_order_coordinate='h1',
            every_unordered_compatible_pair_represented=True,
            physical_prism_order_unchanged=True,
            pair_separation_tolerances_exact=[_pair(2*v) for v in context['tolerance']],
            native_accuracy_relation_strict=False, pair_separation_strict=True,
            pair_separation_expression='(not '+accuracy['expression']+')',
            pair_separation_meaning=(
                'exact strict native separation >2*tolerance' if separator == 'exact' else
                'necessary outer polynomial condition for strict native separation >2*tolerance' if separator == 'outer' else
                'sufficient inner polynomial condition for strict native separation >2*tolerance'),
            accuracy_relation=_plain(accuracy),
            separator=separator, native_separation_exact=separator == 'exact',
            sat_proves_actual_ambiguity=separator in ('exact', 'inner'),
            unsat_proves_no_actual_ambiguity=separator in ('exact', 'outer'),
            rational_thresholds=_plain(accuracy['rational_thresholds']),
            angular_threshold_count=len(accuracy['constants'])+len(accuracy['rational_thresholds']),
            angular_accuracy_constant_count=len(accuracy['constants']),
            angular_constant_exponents=[c['descriptor']['exponent'] for c in accuracy['constants']],
            angular_constant_defining_constraints_degree_at_most=2,
            native_separation_polynomial_degree_at_most=6 if separator == 'exact' else 4,
            sat_interpretation=('two physical explanations of the actual record are separated by >2*tolerance'
                if separator in ('exact', 'inner') else 'outer-separation SAT is inconclusive for actual ambiguity'),
            unsat_interpretation=('every pair of compatible systems differs by at most 2*tolerance in each native coordinate'
                if separator in ('exact', 'outer') else 'inner-separation UNSAT is inconclusive for recoverability'),
            recoverability_requires_feasibility=True,
            arbitrary_feasible_candidate_accuracy_proved=False,
            returned_parameter_estimate=None)
    else:
        metadata.update(sat_interpretation='a physical system in the original prior fits every supplied observation',
                        unsat_interpretation='no physical system in the original prior fits every supplied observation')
    return dict(smt2=text, query_sha256=hashlib.sha256(text.encode()).hexdigest(),
                input_binding=binding, input_sha256=_digest(binding),
                model_names=names, physical_mappings=mappings, metadata=metadata, source_hashes=sources)


def build_feasibility_query(observations, *, eta, sample_indices=None, grid=GRID):
    """Build one all18 full-prior actual-record compatibility query."""
    context = _inputs(observations, eta, sample_indices, grid)
    graph = optical.export_graph(context['indices'], prefix='feasible_',
                                 observations=context['record'], eta=context['eta'])
    return _result(context, [graph], None, 'feasibility')


def build_ambiguity_query(observations, *, eta, tolerance=F(1, 1000),
                          sample_indices=None, grid=GRID, separator='exact', threshold_bits=64):
    """Build two actual-record copies and exact strict >2*tolerance separation.

    The default uses exact algebraic tangent constants. ``outer`` uses
    proved rational lower thresholds: UNSAT is useful, SAT inconclusive.
    ``inner`` uses proved upper thresholds: SAT is useful, UNSAT inconclusive.
    Native .001 means Fraction(1,1000), not a binary64 approximation.
    The text is QF_NRA and contains no backend commands or invocation.
    """
    if separator not in ('exact', 'outer', 'inner'):
        raise ValueError('separator must be exact, outer, or inner')
    if type(threshold_bits) is not int or not 1 <= threshold_bits <= 4096:
        raise ValueError('threshold_bits must be an integer from 1 to 4096')
    context = _inputs(observations, eta, sample_indices, grid, tolerance)
    context['binding'].update(separator=separator, threshold_bits=threshold_bits if separator != 'exact' else None)
    graphs = [optical.export_graph(context['indices'], prefix=prefix,
              observations=context['record'], eta=context['eta']) for prefix in ('left_', 'right_')]
    prior = graphs[0]['metadata']['coordinate_prior']
    relation = native.accuracy_relation(prior, [2*v for v in context['tolerance']],
        graphs[0]['metadata']['physical_symbol_mapping'], graphs[1]['metadata']['physical_symbol_mapping'],
        strict=False, prefix='pair_accuracy')
    relation = _separator_relation(relation, separator, threshold_bits)
    return _result(context, graphs, relation, 'actual_record_ambiguity')
